use keryx_core::{info, log::FORK_KEYWORD};
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

#[derive(Clone)]
pub(crate) struct ForkLogger {
    steps: Arc<AtomicU8>,
    fork_name: &'static str,
    banner_label: &'static str,
    module_name: &'static str,
    show_ascii_art: bool,
}

impl ForkLogger {
    pub fn new(module_name: &'static str, show_ascii_art: bool) -> Self {
        Self::new_with_fork("First Contact", "FIRST CONTACT", module_name, show_ascii_art)
    }

    pub fn new_with_fork(
        fork_name: &'static str,
        banner_label: &'static str,
        module_name: &'static str,
        show_ascii_art: bool,
    ) -> Self {
        Self { steps: Arc::new(AtomicU8::new(Self::ACTIVATE)), fork_name, banner_label, module_name, show_ascii_art }
    }

    const ACTIVATE: u8 = 0;

    pub fn report_activation(&self) -> bool {
        if self.steps.compare_exchange(Self::ACTIVATE, Self::ACTIVATE + 1, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
            if self.show_ascii_art {
                info!(target: FORK_KEYWORD,
                    r#"
 _____ _          _      ____            _             _
|  ___(_)_ __ ___| |_   / ___|___  _ __ | |_ __ _  ___| |_
| |_  | | '__/ __| __| | |   / _ \| '_ \| __/ _` |/ __| __|
|  _| | | |  \__ \ |_  | |__| (_) | | | | || (_| | (__| |_
|_|   |_|_|  |___/\__|  \____\___/|_| |_|\__\__,_|\___|\__|
                       {}
"#,
                    self.banner_label
                );
            }
            info!(target: FORK_KEYWORD, "[{}] Activated for {}", self.fork_name, self.module_name);
            true
        } else {
            false
        }
    }
}
