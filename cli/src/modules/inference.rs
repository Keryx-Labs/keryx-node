use crate::imports::*;
use keryx_consensus_core::collateral::{
    KEY_RELEASE_WINDOW_DAA, PrivateCohortSeed, SERVICE_DRAW_ROUNDS, named_miners, private_cohort_rank, private_cohort_seed, private_target_cohort,
};
use keryx_consensus_core::config::params::{
    CERNO_27B_MODEL_ID, GEMMA_4_26B_A4B_SMALL_MODEL_ID, INKLING_2_MINI_Q6_MODEL_ID, QWEN4_35B_A3B_MODEL_ID, DEEPSEEK_V4_1_FLASH_MODEL_ID, DEEPSEEK_V4_1_FLASH_1214_MODEL_ID, GEMMA_4_12B_ABLITERATED_MODEL_ID, GEMMA_4_26B_A4B_MODEL_ID, GLIDE_9B_MODEL_ID, GLM_4_9B_0414_MODEL_ID,
    GLM_5_3_FLASH_MODEL_ID, INFERENCE_PRICE_MIN_TOKENS_H19, INFERENCE_REWARD_MINIMUMS_FLAT, INFERENCE_REWARD_MINIMUMS_H18, INFERENCE_REWARD_MINIMUMS_V2_H6,
    inference_price_h19, inference_price_ignition, INKLING_2_MINI_MODEL_ID, KEV_4B_MODEL_ID, KIMI_LINEAR_48B_MODEL_ID, LING_3_2_AIR_MODEL_ID, Lineup, Params,
    QWEN3_5_9B_ABLITERATED_MODEL_ID, QWEN3_6_27B_MODEL_ID, QWEN3_8_27B_MODEL_ID, QWEN3_8_27B_TURBO_MODEL_ID, is_decision_model,
    max_split_prompt_len_h19, safe_prompt_len, service_tiers,
};
use keryx_consensus_core::model_schedule::ModelSchedule;
use keryx_consensus_core::constants::{SOMPI_PER_KASPA, TX_VERSION};
use keryx_consensus_core::sign::{Signed, sign_with_multiple_v2};
use keryx_consensus_core::subnets::{SUBNETWORK_ID_AI_REQUEST, SUBNETWORK_ID_AI_REQUEST_PART, SUBNETWORK_ID_AI_RESPONSE};
use keryx_consensus_core::tx::{
    MutableTransaction, ScriptPublicKey, Transaction, TransactionInput, TransactionOutpoint, TransactionOutput, UtxoEntry,
};
use keryx_inference::key_release::ReleaseContext;
use keryx_inference::{
    AiKeyRelease, AiRequestPart, AiResponsePayload, INFERENCE_REWARD_TOKEN_STEP, INFERENCE_VAULT_SCRIPT, MAX_PRIVATE_RECIPIENTS, MIN_AI_REQUEST_PRIORITY_FEE,
    PrivateRequestSecret, max_named_prompt_len, open_response, seal_request, seal_request_h19, seal_request_keyless, seal_request_named, seal_request_v1,
};
use keryx_rpc_core::{RpcHash, RpcTransaction};
use keryx_txscript::pay_to_address_script;
use keryx_verifiable_inference::decision::{
    ANSWER_MAGIC, CERNO_REPEAT_CHARS, DecisionAnswer, DecisionOption, DecisionRequest, MAX_OPTIONS, QuestionType, probabilities,
};
use keryx_wallet_core::account::{BIP32_ACCOUNT_KIND, KEYPAIR_ACCOUNT_KIND};
use std::str::FromStr;
use std::time::{Duration, Instant};
use workflow_core::task::sleep;

/// Display names of the tier models, H6 to H19 lineups.
const MODEL_NAMES: [([u8; 32], &str); 19] = [
    (QWEN3_5_9B_ABLITERATED_MODEL_ID, "Qwen3.5-9B"),
    (GLM_4_9B_0414_MODEL_ID, "GLM-4-9B"),
    (GEMMA_4_12B_ABLITERATED_MODEL_ID, "Gemma-4-12B"),
    (QWEN3_6_27B_MODEL_ID, "Qwen3.6-27B"),
    (QWEN3_8_27B_MODEL_ID, "Qwen3.8-27B"),
    (KIMI_LINEAR_48B_MODEL_ID, "Kimi-Linear-48B"),
    (KEV_4B_MODEL_ID, "Kev-4B"),
    (GLIDE_9B_MODEL_ID, "GLiDE-9B"),
    (GEMMA_4_26B_A4B_MODEL_ID, "Gemma-4-26B"),
    (INKLING_2_MINI_MODEL_ID, "Inkling-2-Mini"),
    (QWEN3_8_27B_TURBO_MODEL_ID, "Qwen3.8-27B-Turbo"),
    (LING_3_2_AIR_MODEL_ID, "Ling-3.2-Air"),
    (GLM_5_3_FLASH_MODEL_ID, "GLM-5.3-Flash"),
    (DEEPSEEK_V4_1_FLASH_MODEL_ID, "DeepSeek-V4.1"),
    (DEEPSEEK_V4_1_FLASH_1214_MODEL_ID, "DeepSeek-V4.1"),
    (GEMMA_4_26B_A4B_SMALL_MODEL_ID, "Gemma-4-26B"),
    (CERNO_27B_MODEL_ID, "Cerno-27B"),
    (INKLING_2_MINI_Q6_MODEL_ID, "Inkling-2-Mini"),
    (QWEN4_35B_A3B_MODEL_ID, "Qwen4-35B-A3B"),
];
/// A request always leaves at least this much change: a tiny change output makes the KIP-9
/// storage mass of the transaction exceed the standard limit and the mempool rejects it.
const MIN_CHANGE_SOMPI: u64 = SOMPI_PER_KASPA;

/// Attempts at sending one part of a prompt.
const PART_SUBMIT_TRIES: usize = 10;
const MAX_INPUTS: usize = 32;
const DEFAULT_MAX_TOKENS: u32 = 256;
/// Tokens the template of a decision adds to each option, at most.
const OPTION_TOKENS: u32 = 8;
const DEFAULT_TIMEOUT_SECS: u64 = 600;
/// DAA score a draw is left to settle for before the key is released to it.
const KEY_RELEASE_DEPTH_DAA: u64 = 20;
/// Window of the providers a request is sealed to beyond the current cohort (~30 min at 10 BPS),
/// so miners that return before the request arms can read it too.
const SEAL_WINDOW_DAA: u64 = 18_000;

/// Private AI inference from the wallet: seal a prompt to the whole cohort of a tier, submit the
/// `AiRequest`, then wait for the sealed answer and decrypt it. The prompt and the answer are
/// readable only by this wallet and the tier's miners; everything else on the chain is public.
/// See `docs/private-inference.md`.
#[derive(Default, Handler)]
#[help("Private AI inference: list responders, send a sealed request, fetch and decrypt the answer")]
pub struct Inference;

impl Inference {
    async fn main(self: Arc<Self>, ctx: &Arc<dyn Context>, argv: Vec<String>, _cmd: &str) -> Result<()> {
        let ctx = ctx.clone().downcast_arc::<KaspaCli>()?;
        let Some(sub) = argv.first() else {
            return self.display_help(ctx).await;
        };
        match sub.as_str() {
            "providers" => self.providers(&ctx, &argv[1..]).await,
            "send" => self.send(&ctx, &argv[1..]).await,
            "decide" => self.decide(&ctx, &argv[1..]).await,
            "fetch" => self.fetch(&ctx, &argv[1..]).await,
            "decrypt" => self.decrypt(&ctx, &argv[1..]).await,
            _ => self.display_help(ctx).await,
        }
    }

    async fn display_help(self: Arc<Self>, ctx: Arc<KaspaCli>) -> Result<()> {
        ctx.term().help(
            &[
                ("inference providers [tier]", "List the responders eligible right now per tier, with the escrow key to seal requests to"),
                (
                    "inference send --tier <n> [--max-tokens N] [--reward KRX] [--fee KRX] [--wait SECS] <prompt | @file>",
                    "Seal a prompt to the whole cohort of the tier and submit the AiRequest",
                ),
                (
                    "inference decide --tier <n> [--type yesno|choice|score] [--state @<file>] [--reward KRX] [--fee KRX] [--wait SECS] <question> [| option[: description]]...",
                    "Ask a decision model: yes/no without options, else one of the options",
                ),
                (
                    "inference fetch <request id> <secret> [--since <block hash>] [--timeout SECS]",
                    "Wait for the sealed answer of a request and decrypt it",
                ),
                (
                    "inference decrypt <request id> <secret> <responder escrow> <@file | hex>",
                    "Decrypt an answer body fetched from IPFS (a response without an inline body)",
                ),
            ],
            None,
        )?;
        Ok(())
    }

    // ── providers ───────────────────────────────────────────────────────────────────────────

    async fn providers(&self, ctx: &Arc<KaspaCli>, args: &[String]) -> Result<()> {
        let tier_filter = match args.first() {
            Some(t) => Some(t.parse::<u32>().map_err(|_| Error::custom("tier must be a number"))?),
            None => None,
        };
        let resp = ctx.wallet().rpc_api().get_service_providers(None).await?;
        tprintln!(ctx, "Service-eligible responders at DAA {} (tier, model, escrow key, identity):", resp.virtual_daa_score);
        let published = published_models(ctx).await?;
        let mut shown = 0;
        for p in resp.providers.iter().filter(|p| tier_filter.is_none_or(|t| t == p.tier)) {
            let known = MODEL_NAMES.iter().find(|(id, _)| *id == p.model_id.as_bytes()).map(|(_, n)| *n);
            let name = known.or_else(|| published.iter().find(|m| m.model_id == p.model_id).map(|m| m.name.as_str())).unwrap_or("?");
            tprintln!(ctx, "  tier {} {:<18} escrow {}  identity {}", p.tier, name, p.escrow_pubkey, p.identity);
            shown += 1;
        }
        if shown == 0 {
            tprintln!(ctx, "  (none: no miner proved a block of that tier inside the eligibility window)");
        } else {
            tprintln!(ctx, "");
            tprintln!(ctx, "`inference send --tier <n>` seals the prompt to every responder of the tier; the first");
            tprintln!(ctx, "credited answer is paid.");
        }
        Ok(())
    }

    // ── send ────────────────────────────────────────────────────────────────────────────────

    async fn send(&self, ctx: &Arc<KaspaCli>, args: &[String]) -> Result<()> {
        let options = RequestOptions::parse(args)?;
        if options.kind.is_some() || options.state.is_some() {
            return Err(Error::custom("--type and --state belong to `inference decide`"));
        }
        let (model_id, daa, lineup) = self.resolve_model(ctx, &options).await?;
        if is_decision_model(&model_id, lineup) {
            return Err(Error::custom("this model only answers decisions: use `inference decide`"));
        }
        let prompt = read_text_argument(&options.words)?;
        if prompt.is_empty() {
            return Err(Error::custom("the prompt is empty: pass it as words after the options, or as @<file>"));
        }
        let max_tokens = options.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
        self.submit(ctx, &options, model_id, daa, max_tokens, prompt.as_bytes(), None).await
    }

    // ── decide ────────────────────────────────────────────────────────

    async fn decide(&self, ctx: &Arc<KaspaCli>, args: &[String]) -> Result<()> {
        let options = RequestOptions::parse(args)?;
        if options.max_tokens.is_some() {
            return Err(Error::custom("a decision generates no tokens: drop --max-tokens"));
        }
        let (model_id, daa, lineup) = self.resolve_model(ctx, &options).await?;
        if !is_decision_model(&model_id, lineup) {
            return Err(Error::custom("this model does not answer decisions: use `inference send`"));
        }
        let state = match options.state.as_deref() {
            Some(arg) => read_text_argument(&[arg.to_string()])?,
            None => String::new(),
        };
        let request = parse_decision(options.kind.as_deref(), state, &options.words.join(" "))?;
        let plain = request.encode();
        let (body, limit) = if lineup.from_h19() {
            (deflate_if_shorter(plain), max_split_prompt_len_h19(&model_id, lineup).unwrap_or_default())
        } else {
            let tier = service_tiers(true, lineup).iter().position(|t| t.model_id == model_id).unwrap_or_default() as u8;
            (plain, safe_prompt_len(tier, 0, lineup).unwrap_or_default() as usize)
        };
        if body.len() > limit {
            return Err(Error::custom(format!("the decision takes {} bytes, the model accepts {limit}", body.len())));
        }
        self.submit(ctx, &options, model_id, daa, 0, &body, Some(&request)).await
    }

    /// The model named by the options at the node's DAA score, that score and its lineup.
    async fn resolve_model(&self, ctx: &Arc<KaspaCli>, options: &RequestOptions) -> Result<([u8; 32], u64, Lineup)> {
        let params = Params::from(ctx.wallet().network_id()?);
        let daa = ctx.wallet().rpc_api().get_service_providers(None).await?.virtual_daa_score;
        let lineup = lineup_of_node(ctx, &params, daa).await?;
        let model_id = match (options.model, options.tier) {
            (Some(m), _) => m,
            (None, Some(t)) => {
                let tiers = service_tiers(params.private_inference_activation.is_active(daa), lineup);
                tiers.get(t).map(|m| m.model_id).ok_or_else(|| Error::custom(format!("--tier must be 0-{}", tiers.len() - 1)))?
            }
            (None, None) => return Err(Error::custom("choose the model with --tier <n> or --model <hex>")),
        };
        Ok((model_id, daa, lineup))
    }

    /// Seals `plain` to the cohort of `model_id`, funds and submits the request.
    #[allow(clippy::too_many_arguments)]
    async fn submit(
        &self,
        ctx: &Arc<KaspaCli>,
        options: &RequestOptions,
        model_id: [u8; 32],
        daa: u64,
        max_tokens: u32,
        plain: &[u8],
        decision: Option<&DecisionRequest>,
    ) -> Result<()> {
        let params = Params::from(ctx.wallet().network_id()?);
        let h19 = params.h19_activation.is_active(daa);
        let ignition = params.ignition_activation.is_active(daa);
        let lineup = lineup_of_node(ctx, &params, daa).await?;
        let estimate = match decision {
            Some(request) => decision_token_estimate(request, model_id == CERNO_27B_MODEL_ID),
            None => token_estimate(&String::from_utf8_lossy(plain)),
        };
        let tier = service_tiers(true, lineup).iter().position(|t| t.model_id == model_id).unwrap_or_default() as u8;
        let room = safe_prompt_len(tier, max_tokens, lineup).unwrap_or(u32::MAX).max(1);
        let prompt_tokens = estimate.max(INFERENCE_PRICE_MIN_TOKENS_H19 as u32).min(room);
        if h19 && estimate > room {
            tprintln!(ctx, "The prompt takes about {estimate} tokens and the model reads {room}: its middle may be cut.");
        }
        let price = if h19 {
            let rate = ctx.wallet().rpc_api().get_krx_rate(None).await?;
            if !rate.active {
                return Err(Error::custom("the node has no KRX rate yet: try again in a moment"));
            }
            if ignition {
                inference_price_ignition(&model_id, plain.len(), prompt_tokens, max_tokens, rate.rate, lineup)
            } else {
                inference_price_h19(&model_id, plain.len(), prompt_tokens, max_tokens, rate.rate)
            }
        } else {
            None
        };
        let fee = match options.fee {
            Some(fee) => fee,
            None => price.map_or(MIN_AI_REQUEST_PRIORITY_FEE, |(_, fee)| fee),
        };
        let reward = match options.reward {
            Some(r) => r,
            None if h19 => price.map(|(reward, _)| reward).ok_or_else(|| Error::custom("this model is not served any more"))?,
            None => {
                let flat = params.private_inference_activation.is_active(daa);
                let table = if params.h18_activation.is_active(daa) {
                    INFERENCE_REWARD_MINIMUMS_H18
                } else if flat {
                    INFERENCE_REWARD_MINIMUMS_FLAT
                } else {
                    INFERENCE_REWARD_MINIMUMS_V2_H6
                };
                let base = table
                    .iter()
                    .find(|(id, _)| *id == model_id)
                    .map(|(_, base)| *base)
                    .ok_or_else(|| Error::custom("this model has no known reward floor: pass --reward <KRX>"))?;
                if flat { base } else { base + (max_tokens as u64).div_ceil(64) * INFERENCE_REWARD_TOKEN_STEP }
            }
        };
        if price.is_none() && fee < MIN_AI_REQUEST_PRIORITY_FEE || price.is_some_and(|(r, f)| reward < r || fee < f) {
            let (r, f) = price.unwrap_or((0, MIN_AI_REQUEST_PRIORITY_FEE));
            return Err(Error::custom(format!(
                "the network asks for at least {} KRX of --reward and {} KRX of --fee",
                sompi_to_kaspa_string(r),
                sompi_to_kaspa_string(f)
            )));
        }

        // Fund it from the wallet: inputs covering reward + fee + change, change at outputs[0],
        // the keyless reward vault at outputs[1] (the layout consensus checks). The inputs come
        // first: the first one seeds the target cohort the prompt is sealed to.
        let account = ctx.wallet().account()?;
        let needed = reward + fee + MIN_CHANGE_SOMPI;
        let mut utxos = account.utxo_context().get_utxos(None, None).await?;
        utxos.sort_by_key(|u| std::cmp::Reverse(u.amount));
        let mut selected = Vec::new();
        let mut total = 0u64;
        for utxo in utxos {
            if total >= needed || selected.len() == MAX_INPUTS {
                break;
            }
            total += utxo.amount;
            selected.push(utxo);
        }
        if total < needed {
            return Err(Error::custom(format!(
                "insufficient mature funds: the request needs {} KRX (reward {} + fee {} + at least {} change)",
                sompi_to_kaspa_string(needed),
                sompi_to_kaspa_string(reward),
                sompi_to_kaspa_string(fee),
                sompi_to_kaspa_string(MIN_CHANGE_SOMPI)
            )));
        }
        let seed = private_cohort_seed(&TransactionOutpoint::from(&selected[0].outpoint));
        let keyless = params.key_release_activation.is_active(daa);
        let recipients = if keyless { Vec::new() } else { cohort_recipients(ctx, &model_id, &seed).await? };
        // Without miners to name, or with a prompt too long to name them, the key waits for the draw.
        let mut named = if keyless { miners_to_name(ctx, &model_id, &seed).await? } else { Vec::new() };
        if plain.len() > max_named_prompt_len(named.len()) {
            named.clear();
        }

        // Seal the prompt: only the escrow keys it is sealed to, or released to once drawn, can open
        // it, and only this secret opens the answers.
        let seal = if params.verifiable_inference_activation.is_active(daa) { seal_request } else { seal_request_v1 };
        let (payload, parts, secret) = if !named.is_empty() {
            seal_request_named(model_id, max_tokens, reward, fee, plain, prompt_tokens, &seed, &named)
                .map(|(payload, secret)| (payload, Vec::new(), secret))
        } else if keyless {
            seal_request_keyless(model_id, max_tokens, reward, fee, plain, prompt_tokens, &seed)
        } else if h19 {
            seal_request_h19(model_id, max_tokens, reward, fee, plain, prompt_tokens, &recipients)
        } else {
            seal(model_id, max_tokens, reward, fee, plain, &recipients).map(|(payload, secret)| (payload, Vec::new(), secret))
        }
        .map_err(|e| Error::custom(e.to_string()))?;

        let change_address = account.change_address()?;
        let mut addresses: Vec<Address> = selected.iter().filter_map(|u| u.address.clone()).collect();
        addresses.sort();
        addresses.dedup();
        let keys = self.private_keys_for(ctx, &account, &addresses).await?;
        let payload = payload.serialize();

        let inputs: Vec<TransactionInput> =
            selected.iter().map(|u| TransactionInput::new(TransactionOutpoint::from(&u.outpoint), vec![], 0, 1)).collect();
        let entries: Vec<UtxoEntry> =
            selected.iter().map(|u| UtxoEntry::new(u.amount, u.script_public_key.clone(), u.block_daa_score, u.is_coinbase, u.covenant_id)).collect();
        let signed = |fee: u64| -> Result<Transaction> {
            let change = total.checked_sub(reward + fee).filter(|c| *c > 0).ok_or_else(|| Error::custom("insufficient mature funds for the network fee"))?;
            let outputs = vec![
                TransactionOutput::new(change, pay_to_address_script(&change_address)),
                TransactionOutput::new(reward, ScriptPublicKey::new(0, INFERENCE_VAULT_SCRIPT.to_vec().into())),
            ];
            let tx = Transaction::new_non_finalized(TX_VERSION, inputs.clone(), outputs, 0, SUBNETWORK_ID_AI_REQUEST, 0, payload.clone());
            let mut tx = match sign_with_multiple_v2(MutableTransaction::with_entries(tx, entries.clone()), &keys) {
                Signed::Fully(mtx) => mtx.tx,
                Signed::Partially(_) => return Err(Error::custom("could not sign every input with the account keys")),
            };
            tx.finalize();
            Ok(tx)
        };
        let tx = signed(fee)?;
        let request_id = tx.id();

        let rpc = ctx.wallet().rpc_api();
        // The answer can only appear after the request: remember where the DAG was.
        let since = rpc.get_block_dag_info().await?.sink;
        let rpc_tx: RpcTransaction = (&tx).into();
        rpc.submit_transaction(rpc_tx, false).await?;

        tprintln!(ctx, "Private inference request submitted");
        tprintln!(ctx, "  request id : {request_id}");
        tprintln!(ctx, "  secret     : {}   (keep it: the answer cannot be read without it)", secret.to_hex());
        tprintln!(
            ctx,
            "  model      : {}  max_tokens {max_tokens}  reward {} KRX  fee {} KRX",
            hex::encode(model_id),
            sompi_to_kaspa_string(reward),
            sompi_to_kaspa_string(fee)
        );
        if !named.is_empty() {
            tprintln!(ctx, "  sealed to  : {} escrow keys of the miners named", named.len());
        } else if !keyless {
            tprintln!(ctx, "  sealed to  : {} escrow keys of the tier cohort", recipients.len());
        }
        tprintln!(ctx, "  since block: {since}");
        let parts_total = parts.len();
        for (index, data) in parts.into_iter().enumerate() {
            let payload = AiRequestPart { request_txid: request_id.as_bytes(), index: index as u8, data }.serialize();
            let part = Transaction::new(0, vec![], vec![], 0, SUBNETWORK_ID_AI_REQUEST_PART, 0, payload);
            let mut tries = 0;
            while let Err(e) = rpc.submit_transaction((&part).into(), false).await {
                tries += 1;
                if tries == PART_SUBMIT_TRIES {
                    tprintln!(ctx, "  prompt     : part {} of {parts_total} was refused ({e})", index + 1);
                    break;
                }
                sleep(Duration::from_secs(1)).await;
            }
        }
        if parts_total > 0 {
            tprintln!(ctx, "  prompt     : sent in {parts_total} parts");
        }
        tprintln!(ctx, "");
        if keyless {
            tprintln!(ctx, "Keep this command running until the answer: it sends the key to any miners drawn later.");
        }
        tprintln!(ctx, "Fetch the answer later with: inference fetch {request_id} {} --since {since}", secret.to_hex());

        if let Some(timeout) = options.wait.or(keyless.then_some(DEFAULT_TIMEOUT_SECS)) {
            tprintln!(ctx, "");
            self.wait_for_answer(ctx, request_id.as_bytes(), &secret, since, timeout, decision).await?;
        }
        Ok(())
    }

    /// The spending keys of `addresses` in the account: BIP32 accounts derive them per address,
    /// keypair accounts hold a single one.
    async fn private_keys_for(&self, ctx: &Arc<KaspaCli>, account: &Arc<dyn Account>, addresses: &[Address]) -> Result<Vec<[u8; 32]>> {
        let (wallet_secret, payment_secret) = ctx.ask_wallet_secret(Some(account)).await?;
        let keydata = account.prv_key_data(wallet_secret).await?;
        match account.account_kind().as_ref() {
            BIP32_ACCOUNT_KIND => {
                let account = account.clone().as_derivation_capable()?;
                let refs: Vec<&Address> = addresses.iter().collect();
                let (receive, change) = account.derivation().addresses_indexes(&refs)?;
                let keys = account.create_private_keys(&keydata, &payment_secret, &receive, &change)?;
                if keys.len() < addresses.len() {
                    return Err(Error::custom("could not derive a key for every input address of this account"));
                }
                Ok(keys.into_iter().map(|(_, key)| key.secret_bytes()).collect())
            }
            KEYPAIR_ACCOUNT_KIND => {
                let decrypted = keydata.payload.decrypt(payment_secret.as_ref())?;
                let key = decrypted.as_secret_key()?.ok_or_else(|| Error::custom("the keypair account has no secret key"))?;
                Ok(vec![key.secret_bytes()])
            }
            _ => Err(Error::custom("unsupported account kind")),
        }
    }

    // ── fetch ───────────────────────────────────────────────────────────────────────────────

    async fn fetch(&self, ctx: &Arc<KaspaCli>, args: &[String]) -> Result<()> {
        if args.len() < 2 {
            return Err(Error::custom("usage: inference fetch <request id> <secret> [--since <block hash>] [--timeout SECS]"));
        }
        let request_hash = parse_hex32(&args[0], "request id")?;
        let secret = PrivateRequestSecret::from_hex(&args[1]).map_err(|e| Error::custom(e.to_string()))?;
        let mut since: Option<RpcHash> = None;
        let mut timeout = DEFAULT_TIMEOUT_SECS;
        let mut i = 2;
        while i < args.len() {
            match args[i].as_str() {
                "--since" => {
                    let v = args.get(i + 1).ok_or_else(|| Error::custom("--since needs a block hash"))?;
                    since = Some(RpcHash::from_str(v).map_err(|_| Error::custom("--since must be a block hash"))?);
                    i += 2;
                }
                "--timeout" => {
                    let v = args.get(i + 1).ok_or_else(|| Error::custom("--timeout needs seconds"))?;
                    timeout = v.parse::<u64>().map_err(|_| Error::custom("--timeout must be seconds"))?;
                    i += 2;
                }
                other => return Err(Error::custom(format!("unknown option {other}"))),
            }
        }
        let since = match since {
            Some(h) => h,
            None => ctx.wallet().rpc_api().get_block_dag_info().await?.sink,
        };
        self.wait_for_answer(ctx, request_hash, &secret, since, timeout, None).await
    }

    /// Releases the key of a request sealed without recipients to the miners it awaits, if any.
    /// The list of miners is the node's: use a node you trust. Returns whether it still holds the
    /// request.
    async fn release_key(&self, ctx: &Arc<KaspaCli>, request_id: RpcHash, secret: &PrivateRequestSecret) -> Result<bool> {
        let rpc = ctx.wallet().rpc_api();
        let key = rpc.get_request_key(request_id).await?;
        if key.awaited_round == 0 {
            return Ok(key.pending);
        }
        let round = u8::try_from(key.awaited_round).ok().filter(|r| *r <= SERVICE_DRAW_ROUNDS).ok_or_else(|| Error::custom("unknown draw"))?;
        // A draw this recent can still change with the chain.
        let drawn_daa = key.deadline_daa.saturating_sub(KEY_RELEASE_WINDOW_DAA);
        if rpc.get_server_info().await?.virtual_daa_score < drawn_daa + KEY_RELEASE_DEPTH_DAA {
            return Ok(true);
        }
        let context = ReleaseContext { request_txid: request_id.as_bytes(), round };
        let escrows: Vec<[u8; 32]> = key.awaited_escrows.iter().map(|e| e.as_bytes()).collect();
        let release = secret.release_key(&context, &escrows).map_err(|e| Error::custom(e.to_string()))?;
        let payload = AiKeyRelease { context, release }.serialize();
        let tx = Transaction::new(0, vec![], vec![], 0, SUBNETWORK_ID_AI_REQUEST_PART, 0, payload);
        // It stays awaited until a block carries it.
        if rpc.get_mempool_entry(tx.id(), false, false).await.is_err() {
            rpc.submit_transaction((&tx).into(), false).await?;
            tprintln!(ctx, "  key        : sent to {} miners (draw {round})", escrows.len());
        }
        Ok(true)
    }

    /// Polls the mempool and every block past `since` for a signed `AiResponse` to
    /// `request_hash`, and decrypts the first inline body that opens with `secret`.
    async fn wait_for_answer(
        &self,
        ctx: &Arc<KaspaCli>,
        request_hash: [u8; 32],
        secret: &PrivateRequestSecret,
        since: RpcHash,
        timeout: u64,
        decision: Option<&DecisionRequest>,
    ) -> Result<()> {
        let rpc = ctx.wallet().rpc_api();
        let deadline = Instant::now() + Duration::from_secs(timeout);
        let mut low = since;
        let mut reported: Vec<RpcHash> = Vec::new();
        tprintln!(ctx, "Waiting up to {timeout}s for a sealed answer to {}...", hex::encode(request_hash));
        let mut key_error = String::new();
        let mut held = false;
        loop {
            if secret.is_keyless() {
                let error = match self.release_key(ctx, RpcHash::from_bytes(request_hash), secret).await {
                    Ok(pending) => {
                        if held && !pending {
                            tprintln!(ctx, "The request is over: answered, or expired without its key or an answer.");
                        }
                        held = pending;
                        String::new()
                    }
                    Err(e) => e.to_string(),
                };
                if !error.is_empty() && error != key_error {
                    tprintln!(ctx, "  key        : not sent yet ({error}), trying again");
                }
                key_error = error;
            }
            let mut candidates: Vec<RpcTransaction> = Vec::new();
            match rpc.get_mempool_entries(false, false).await {
                Ok(entries) => candidates.extend(entries.into_iter().map(|entry| entry.transaction)),
                Err(e) if !secret.is_keyless() => return Err(e.into()),
                Err(_) => {}
            }
            match rpc.get_blocks(Some(low), true, true).await {
                Ok(blocks) => {
                    for block in blocks.blocks {
                        candidates.extend(block.transactions);
                    }
                    if let Some(last) = blocks.block_hashes.last() {
                        low = *last;
                    }
                }
                Err(e) if !secret.is_keyless() => return Err(e.into()),
                Err(_) => {}
            }
            for tx in candidates {
                if tx.subnetwork_id != SUBNETWORK_ID_AI_RESPONSE {
                    continue;
                }
                let Some(resp) = AiResponsePayload::deserialize(&tx.payload) else { continue };
                if resp.request_hash != request_hash {
                    continue;
                }
                let txid = tx.verbose_data.as_ref().map(|v| v.transaction_id).unwrap_or_default();
                if reported.contains(&txid) {
                    continue;
                }
                reported.push(txid);
                let Some(responder) = resp.responder.as_ref() else {
                    tprintln!(ctx, "Ignoring an unsigned (v1) response: it cannot carry a sealed answer.");
                    continue;
                };
                match resp.private_body.as_deref() {
                    Some(body) => match open_response(secret, &request_hash, &responder.escrow_pubkey, body) {
                        Ok(answer) => {
                            tprintln!(
                                ctx,
                                "Answer from responder {} ({} tokens):",
                                hex::encode(responder.escrow_pubkey),
                                resp.response_length
                            );
                            tprintln!(ctx, "");
                            tprintln!(ctx, "{}", answer_text(decision, &answer));
                            return Ok(());
                        }
                        Err(e) => tprintln!(
                            ctx,
                            "A response from {} did not open ({e}); still waiting.",
                            hex::encode(responder.escrow_pubkey)
                        ),
                    },
                    None => {
                        tprintln!(
                            ctx,
                            "Responder {} published its answer on IPFS only: CID {}",
                            hex::encode(responder.escrow_pubkey),
                            resp.cid_v0()
                        );
                        tprintln!(
                            ctx,
                            "Fetch the CID and decrypt it with: inference decrypt {} {} {} @<file>",
                            hex::encode(request_hash),
                            secret.to_hex(),
                            hex::encode(responder.escrow_pubkey)
                        );
                        return Ok(());
                    }
                }
            }
            if Instant::now() >= deadline {
                tprintln!(
                    ctx,
                    "No answer within {timeout}s. Retry with: inference fetch {} {} --since {low}",
                    hex::encode(request_hash),
                    secret.to_hex()
                );
                return Ok(());
            }
            sleep(Duration::from_millis(if secret.is_keyless() { 500 } else { 2_000 })).await;
        }
    }

    // ── decrypt ─────────────────────────────────────────────────────────────────────────────

    async fn decrypt(&self, ctx: &Arc<KaspaCli>, args: &[String]) -> Result<()> {
        if args.len() < 4 {
            return Err(Error::custom("usage: inference decrypt <request id> <secret> <responder escrow> <@file | hex>"));
        }
        let request_hash = parse_hex32(&args[0], "request id")?;
        let secret = PrivateRequestSecret::from_hex(&args[1]).map_err(|e| Error::custom(e.to_string()))?;
        let responder = parse_hex32(&args[2], "responder escrow key")?;
        let body = match args[3].strip_prefix('@') {
            Some(path) => std::fs::read(path).map_err(|e| Error::custom(format!("cannot read {path}: {e}")))?,
            None => hex::decode(args[3].trim()).map_err(|_| Error::custom("the answer body must be @<file> or hex"))?,
        };
        let answer = open_response(&secret, &request_hash, &responder, &body).map_err(|e| Error::custom(e.to_string()))?;
        tprintln!(ctx, "{}", answer_text(None, &answer));
        Ok(())
    }
}

/// Options shared by `send` and `decide`; `words` is the rest of the line.
#[derive(Default, Debug, PartialEq)]
struct RequestOptions {
    tier: Option<usize>,
    model: Option<[u8; 32]>,
    max_tokens: Option<u32>,
    reward: Option<u64>,
    fee: Option<u64>,
    wait: Option<u64>,
    kind: Option<String>,
    state: Option<String>,
    words: Vec<String>,
}

impl RequestOptions {
    fn parse(args: &[String]) -> Result<Self> {
        let mut options = Self::default();
        let mut args = args.iter();
        while let Some(arg) = args.next() {
            let name = arg.as_str();
            if !matches!(name, "--to" | "--tier" | "--model" | "--max-tokens" | "--reward" | "--fee" | "--wait" | "--type" | "--state") {
                options.words.push(arg.clone());
                continue;
            }
            if name == "--to" {
                return Err(Error::custom("--to is gone: a request is sealed to the whole cohort of its tier"));
            }
            let value = args.next().ok_or_else(|| Error::custom(format!("{name} needs a value")))?;
            let number = || value.parse::<u64>().map_err(|_| Error::custom(format!("{name} must be a number")));
            match name {
                "--tier" => options.tier = Some(number()? as usize),
                "--model" => options.model = Some(parse_hex32(value, "model id")?),
                "--max-tokens" => {
                    options.max_tokens = Some(u32::try_from(number()?).map_err(|_| Error::custom("--max-tokens is too large"))?)
                }
                "--reward" => options.reward = Some(try_parse_required_nonzero_kaspa_as_sompi_u64(Some(value))?),
                "--fee" => options.fee = Some(try_parse_required_nonzero_kaspa_as_sompi_u64(Some(value))?),
                "--wait" => options.wait = Some(number()?),
                "--type" => options.kind = Some(value.clone()),
                "--state" if value.starts_with('@') => options.state = Some(value.clone()),
                "--state" => return Err(Error::custom("--state takes @<file>")),
                _ => unreachable!(),
            }
        }
        Ok(options)
    }
}

/// A decision from `<question> [| option[: description]]...`. Without a type, no option means a
/// yes/no question and options mean a choice.
fn parse_decision(kind: Option<&str>, state: String, line: &str) -> Result<DecisionRequest> {
    let mut parts = line.split('|').map(str::trim);
    let instructions = parts.next().unwrap_or_default().to_string();
    let rows: Vec<&str> = parts.filter(|p| !p.is_empty()).collect();
    if instructions.is_empty() {
        return Err(Error::custom("the question is empty: pass it after the options"));
    }
    let kind = match kind {
        None if rows.is_empty() => QuestionType::Noul,
        None | Some("choice") => QuestionType::Choice,
        Some("yesno") => QuestionType::Noul,
        Some("score") => QuestionType::Score,
        Some(other) => return Err(Error::custom(format!("unknown decision type {other}: yesno, choice or score"))),
    };
    let option = |key: &str, description: &str| DecisionOption { key: key.trim().to_string(), description: description.trim().to_string() };
    let options: Vec<DecisionOption> = match kind {
        QuestionType::Noul if !rows.is_empty() => return Err(Error::custom("a yes/no question takes no options")),
        QuestionType::Noul => vec![option("false", ""), option("true", "")],
        QuestionType::Score => rows.iter().enumerate().map(|(i, row)| option(&(i + 1).to_string(), row)).collect(),
        QuestionType::Choice => rows.iter().map(|row| row.split_once(':').map_or_else(|| option(row, ""), |(k, d)| option(k, d))).collect(),
    };
    if options.len() > MAX_OPTIONS || options.iter().any(|o| o.key.len().max(o.description.len()) > u16::MAX as usize) {
        return Err(Error::custom(format!("at most {MAX_OPTIONS} options, under 64 KiB each")));
    }
    let request = DecisionRequest { kind, state, instructions, options };
    DecisionRequest::decode(&request.encode()).ok_or_else(|| Error::custom("give the options after the question, separated by |"))
}

const COMPRESSED_MAGIC: [u8; 4] = [0x00, b'K', b'Z', 0x01];
const MAX_INFLATED_LEN: u64 = 2 << 20;

/// `plain` deflated behind the compression magic when that is shorter.
fn deflate_if_shorter(plain: Vec<u8>) -> Vec<u8> {
    use std::io::Write;
    let mut out = COMPRESSED_MAGIC.to_vec();
    let mut encoder = flate2::write::DeflateEncoder::new(&mut out, flate2::Compression::best());
    if encoder.write_all(&plain).is_err() || encoder.finish().is_err() || out.len() >= plain.len() {
        return plain;
    }
    out
}

/// `body` inflated when it carries the compression magic, cut at the cap.
fn inflate_answer(body: &[u8]) -> Vec<u8> {
    use std::io::Read;
    let Some(deflated) = body.strip_prefix(&COMPRESSED_MAGIC[..]) else { return body.to_vec() };
    let mut out = Vec::new();
    match flate2::read::DeflateDecoder::new(deflated).take(MAX_INFLATED_LEN).read_to_end(&mut out) {
        Err(_) if out.is_empty() => body.to_vec(),
        _ => out,
    }
}

/// Letters and digits past which a run without a break is not read as words.
const LONG_RUN: usize = 30;

/// Models published on chain; none when the node does not serve them.
async fn published_models(ctx: &Arc<KaspaCli>) -> Result<Vec<keryx_rpc_core::RpcPublishedModel>> {
    Ok(ctx.wallet().rpc_api().get_reward_grids(None).await.map(|grids| grids.models).unwrap_or_default())
}

/// Lineup at `daa`, with the models published on chain.
async fn lineup_of_node(ctx: &Arc<KaspaCli>, params: &Params, daa: u64) -> Result<Lineup> {
    let lineup = Lineup::at(params.h18_activation, params.h19_activation, daa);
    if !params.ignition_activation.is_active(daa) {
        return Ok(lineup);
    }
    let models = ctx.wallet().rpc_api().get_reward_grids(None).await?.models;
    let payloads = models.iter().map(|m| Ok((m.from_daa, Vec::from_hex(&m.payload)?))).collect::<Result<Vec<_>>>()?;
    let schedule = ModelSchedule::from_publications(payloads.iter().map(|(from, p)| (*from, &p[..])))
        .ok_or_else(|| Error::custom("this wallet cannot read the models of the node: update it"))?;
    Ok(lineup.published(Some(schedule), daa))
}

/// Tokens `text` takes with any model of the lineup, rounded up by a fifth. MUST match the web
/// wallet's `tokenEstimate`.
fn token_estimate(text: &str) -> u32 {
    #[derive(PartialEq)]
    enum Last {
        Start,
        Lower,
        Upper,
        Digit,
        Space,
        Line,
        Sign,
        Other,
    }
    let word = |n: usize| match n {
        0 => 0,
        1..=14 => 10 + n.saturating_sub(4),
        _ => 5 * n,
    };
    let run = |cost: usize, len: usize| if len > LONG_RUN { cost.max(9 * len) } else { cost };
    // in tenths of a token
    let (mut tenths, mut letters, mut len, mut cost, mut last) = (0, 0, 0, 0, Last::Start);
    for c in text.chars() {
        if c.is_ascii_alphanumeric() {
            if c.is_ascii_digit() || (c.is_ascii_uppercase() && last == Last::Lower) {
                cost += word(letters);
                letters = 0;
            }
            if c.is_ascii_digit() { cost += 10 } else { letters += 1 }
            len += 1;
            last = if c.is_ascii_digit() { Last::Digit } else if c.is_ascii_uppercase() { Last::Upper } else { Last::Lower };
            continue;
        }
        tenths += run(cost + word(letters), len);
        (letters, len, cost) = (0, 0, 0);
        (tenths, last) = match c {
            ' ' => (tenths + if matches!(last, Last::Space | Last::Line) { 2 } else { 0 }, Last::Space),
            '\n' | '\t' | '\r' => (tenths + if last == Last::Line { 3 } else { 8 }, Last::Line),
            '\0'..='\x7f' => (tenths + if last == Last::Sign { 6 } else { 9 }, Last::Sign),
            '\u{80}'..='\u{24f}' | '\u{900}'..='\u{ffff}' => (tenths + 12, Last::Other),
            '\u{250}'..='\u{58f}' => (tenths + 8, Last::Other),
            '\u{590}'..='\u{8ff}' => (tenths + 11, Last::Other),
            _ => (tenths + 30, Last::Other),
        };
    }
    tenths += run(cost + word(letters), len);
    (tenths * 12).div_ceil(100).min(text.len()).min(u32::MAX as usize) as u32
}

/// Tokens the prompt of a decision takes, its template left out; `repeats` when the model reads a
/// short request twice.
fn decision_token_estimate(request: &DecisionRequest, repeats: bool) -> u32 {
    let chars = |s: &str| s.chars().count();
    let (mut tokens, mut size) = (token_estimate(&request.state) + token_estimate(&request.instructions), chars(&request.state) + chars(&request.instructions));
    for o in &request.options {
        tokens += token_estimate(&o.key) + token_estimate(&o.description) + OPTION_TOKENS;
        size += chars(&o.key) + chars(&o.description);
    }
    if repeats && size <= CERNO_REPEAT_CHARS { 2 * tokens } else { tokens }
}

/// Readable form of an answer: its text, or the options of a decision by decreasing probability.
fn answer_text(decision: Option<&DecisionRequest>, body: &[u8]) -> String {
    let body = &inflate_answer(body)[..];
    let answer = match body.starts_with(ANSWER_MAGIC).then(|| DecisionAnswer::decode(body)).flatten() {
        Some(answer) if answer.scores.iter().all(|s| s.is_finite()) => answer,
        _ => return String::from_utf8_lossy(body).into_owned(),
    };
    let labels = decision.filter(|r| r.options.len() == answer.scores.len()).map(|r| r.options.iter().map(|o| option_label(r.kind, o)));
    let labels: Vec<String> =
        labels.map_or_else(|| (1..=answer.scores.len()).map(|i| format!("option {i}")).collect(), |labels| labels.collect());
    let mut rows: Vec<(f64, String)> = probabilities(&answer.scores, 1.0).into_iter().zip(labels).collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    rows.iter().map(|(p, label)| format!("{:>6.1}%  {label}", p * 100.0)).collect::<Vec<_>>().join("\n")
}

fn option_label(kind: QuestionType, option: &DecisionOption) -> String {
    match kind {
        QuestionType::Noul if option.key == "true" => "yes".to_string(),
        QuestionType::Noul => "no".to_string(),
        QuestionType::Score => format!("{}. {}", option.key, option.description),
        QuestionType::Choice if option.description.is_empty() => option.key.clone(),
        QuestionType::Choice => format!("{}: {}", option.key, option.description),
    }
}

/// The escrow keys of the miners a request seeded with `seed` names, ascending.
async fn miners_to_name(ctx: &Arc<KaspaCli>, model_id: &[u8; 32], seed: &PrivateCohortSeed) -> Result<Vec<[u8; 32]>> {
    let request = keryx_rpc_core::GetServiceProvidersRequest { window_daa: None, with_blocks: true };
    let resp = ctx.wallet().rpc_api().get_service_providers_call(None, request).await?;
    let pool: Vec<(RpcHash, RpcHash, u64)> = resp
        .providers
        .iter()
        .filter(|p| p.model_id.as_bytes() == *model_id && p.blocks > 0)
        .map(|p| (p.identity, p.escrow_pubkey, p.blocks))
        .collect();
    let mut escrows: Vec<[u8; 32]> = named_miners(seed, &pool).iter().map(|(_, escrow)| escrow.as_bytes()).collect();
    escrows.sort_unstable();
    Ok(escrows)
}

/// The escrow keys a request for `model_id` seeded with `seed` is sealed to: the target cohort of
/// its tier, completed by rank with the tier's providers of the last `SEAL_WINDOW_DAA` up to the
/// recipient cap.
async fn cohort_recipients(ctx: &Arc<KaspaCli>, model_id: &[u8; 32], seed: &PrivateCohortSeed) -> Result<Vec<[u8; 32]>> {
    let rpc = ctx.wallet().rpc_api();
    if !MODEL_NAMES.iter().any(|(id, _)| id == model_id) && !published_models(ctx).await?.iter().any(|m| m.model_id.as_bytes() == *model_id) {
        return Err(Error::custom("unknown model: no tier serves it"));
    }
    let keys_of = |resp: &keryx_rpc_core::GetServiceProvidersResponse| -> Vec<[u8; 32]> {
        let mut keys: Vec<[u8; 32]> = resp.providers.iter().filter(|p| p.model_id.as_bytes() == *model_id).map(|p| p.escrow_pubkey.as_bytes()).collect();
        keys.sort_unstable();
        keys.dedup();
        keys
    };
    let cohort: Vec<RpcHash> = keys_of(&rpc.get_service_providers(None).await?).into_iter().map(RpcHash::from_bytes).collect();
    let mut recipients: Vec<[u8; 32]> = private_target_cohort(seed, &cohort).into_iter().map(|k| k.as_bytes()).collect();
    if recipients.is_empty() {
        return Err(Error::custom("no miner of this tier is eligible right now: the request could not be served"));
    }
    let mut extra: Vec<[u8; 32]> =
        keys_of(&rpc.get_service_providers(Some(SEAL_WINDOW_DAA)).await?).into_iter().filter(|k| !recipients.contains(k)).collect();
    extra.sort_by_cached_key(|k| (private_cohort_rank(seed, k), *k));
    extra.truncate(MAX_PRIVATE_RECIPIENTS.saturating_sub(recipients.len()));
    recipients.extend(extra);
    Ok(recipients)
}

fn parse_hex32(s: &str, what: &str) -> Result<[u8; 32]> {
    let bytes = hex::decode(s.trim()).map_err(|_| Error::custom(format!("{what} must be 64 hex characters")))?;
    bytes.try_into().map_err(|_| Error::custom(format!("{what} must be 32 bytes (64 hex characters)")))
}

/// The prompt: the words after the options joined by spaces, or the exact content of `@<file>`.
fn read_text_argument(words: &[String]) -> Result<String> {
    if let [single] = words
        && let Some(path) = single.strip_prefix('@')
    {
        return std::fs::read_to_string(path).map_err(|e| Error::custom(format!("cannot read {path}: {e}")));
    }
    Ok(words.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_estimates_match_the_web_wallet() {
        for (text, tokens) in [
            ("", 0),
            ("Hello, world!", 5),
            ("fn main() {\n    let parsedOptions = 42;\n}", 18),
            ("Quelle est la capitale de la France ?", 11),
            ("日本語のテキスト", 12),
            (&"deadbeef".repeat(8), 64),
        ] {
            assert_eq!(token_estimate(text), tokens, "{text}");
        }
        let option = |key: &str| DecisionOption { key: key.into(), description: String::new() };
        let request = DecisionRequest { kind: QuestionType::Choice, state: "Hello, world!".into(), instructions: String::new(), options: vec![option("a"), option("b")] };
        assert_eq!((decision_token_estimate(&request, false), decision_token_estimate(&request, true)), (23, 46));
        let long = DecisionRequest { state: "word ".repeat(3_000), ..request };
        assert_eq!(decision_token_estimate(&long, false), decision_token_estimate(&long, true));
    }

    fn words(line: &str) -> Vec<String> {
        line.split(' ').map(str::to_string).collect()
    }

    #[test]
    fn options_come_before_or_after_the_text() {
        let options = RequestOptions::parse(&words("--tier 1 is it --wait 30 safe ?")).unwrap();
        assert_eq!((options.tier, options.wait), (Some(1), Some(30)));
        assert_eq!(options.words.join(" "), "is it safe ?");
        assert!(RequestOptions::parse(&words("--tier")).is_err());
        assert!(RequestOptions::parse(&words("--tier x")).is_err());
        assert!(RequestOptions::parse(&words("--state text")).is_err());
    }

    #[test]
    fn decisions_parse_from_one_line() {
        let parse = |kind, line| parse_decision(kind, String::new(), line);
        let yesno = parse(None, "is it safe ?").unwrap();
        assert_eq!((yesno.kind, yesno.options.len()), (QuestionType::Noul, 2));
        let choice = parse(None, "which one ? | A: cheap | B").unwrap();
        assert_eq!(choice.kind, QuestionType::Choice);
        assert_eq!(choice.options[0], DecisionOption { key: "A".into(), description: "cheap".into() });
        assert_eq!(choice.options[1], DecisionOption { key: "B".into(), description: String::new() });
        let score = parse(Some("score"), "how risky ? | low | high").unwrap();
        assert_eq!(score.options[1], DecisionOption { key: "2".into(), description: "high".into() });

        assert!(parse(None, "").is_err());
        assert!(parse(Some("choice"), "which one ?").is_err());
        assert!(parse(Some("yesno"), "which one ? | A").is_err());
        assert!(parse(Some("other"), "which one ? | A").is_err());
        assert!(parse(None, &format!("q{}", " | a".repeat(MAX_OPTIONS + 1))).is_err());
    }

    #[test]
    fn decision_answers_are_listed_by_probability() {
        let request = parse_decision(None, String::new(), "is it safe ?").unwrap();
        let body = DecisionAnswer { positions: vec![3, 5], scores: vec![0.0, 2.0] }.encode();
        assert_eq!(answer_text(Some(&request), &body), "  88.1%  yes\n  11.9%  no");
        assert_eq!(answer_text(None, &body), "  88.1%  option 2\n  11.9%  option 1");
        assert_eq!(answer_text(None, b"plain text"), "plain text");
        assert_eq!(answer_text(None, b"KXDA is not a decision"), "KXDA is not a decision");
    }

    #[test]
    fn long_decisions_go_deflated() {
        let short = b"KXDQ".to_vec();
        assert_eq!(deflate_if_shorter(short.clone()), short);
        let long = "state of the build: every test passes\n".repeat(2_000).into_bytes();
        let packed = deflate_if_shorter(long.clone());
        assert!(packed.starts_with(&COMPRESSED_MAGIC) && packed.len() < long.len() / 10);
        assert_eq!(inflate_answer(&packed), long);
    }

    #[test]
    fn compressed_answers_are_inflated() {
        use std::io::Write;
        let deflate = |plain: &[u8]| {
            let mut out = COMPRESSED_MAGIC.to_vec();
            let mut enc = flate2::write::DeflateEncoder::new(&mut out, flate2::Compression::best());
            enc.write_all(plain).unwrap();
            enc.finish().unwrap();
            out
        };
        let text = "a long answer ".repeat(20);
        assert_eq!(answer_text(None, &deflate(text.as_bytes())), text);
        let request = parse_decision(None, String::new(), "is it safe ?").unwrap();
        let decision = DecisionAnswer { positions: vec![3, 5], scores: vec![0.0, 2.0] }.encode();
        assert_eq!(answer_text(Some(&request), &deflate(&decision)), "  88.1%  yes\n  11.9%  no");
    }

    #[test]
    fn every_tier_model_has_a_name() {
        for (private, lineup) in [(false, Lineup::H14), (true, Lineup::H14), (true, Lineup::H18), (true, Lineup::H19)] {
            assert!(service_tiers(private, lineup).iter().all(|t| MODEL_NAMES.iter().any(|(id, _)| *id == t.model_id)));
        }
    }
}
