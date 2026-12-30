use keryx_core::info;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

const FIRST_CONTACT_ART: &str = r#" _____ _          _      ____            _             _
|  ___(_)_ __ ___| |_   / ___|___  _ __ | |_ __ _  ___| |_
| |_  | | '__/ __| __| | |   / _ \| '_ \| __/ _` |/ __| __|
|  _| | | |  \__ \ |_  | |__| (_) | | | | || (_| | (__| |_
|_|   |_|_|  |___/\__|  \____\___/|_| |_|\__\__,_|\___|\__|"#;

const IGNITION_ART: &str = r#" ___            _ _   _
|_ _|__ _ _ __ (_) |_(_) ___  _ __
 | |/ _` | '_ \| | __| |/ _ \| '_ \
 | | (_| | | | | | |_| | (_) | | | |
|___\__, |_| |_|_|\__|_|\___/|_| |_|
    |___/"#;

#[derive(Clone)]
pub(crate) struct ForkLogger {
    steps: Arc<AtomicU8>,
    fork_name: &'static str,
    banner_label: &'static str,
    ascii_art: &'static str,
    module_name: &'static str,
    show_ascii_art: bool,
}

impl ForkLogger {
    pub fn new(module_name: &'static str, show_ascii_art: bool) -> Self {
        Self::new_with_fork("First Contact", "FIRST CONTACT", FIRST_CONTACT_ART, module_name, show_ascii_art)
    }

    pub fn ignition(module_name: &'static str) -> Self {
        Self::new_with_fork("Ignition", "IGNITION", IGNITION_ART, module_name, true)
    }

    pub fn new_with_fork(
        fork_name: &'static str,
        banner_label: &'static str,
        ascii_art: &'static str,
        module_name: &'static str,
        show_ascii_art: bool,
    ) -> Self {
        Self { steps: Arc::new(AtomicU8::new(Self::ACTIVATE)), fork_name, banner_label, ascii_art, module_name, show_ascii_art }
    }

    const ACTIVATE: u8 = 0;

    pub fn report_activation(&self) -> bool {
        if self.steps.compare_exchange(Self::ACTIVATE, Self::ACTIVATE + 1, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
            if self.show_ascii_art {
                info!("\n{}\n                       {}\n", self.ascii_art, self.banner_label);
            }
            info!("[{}] Activated for {}", self.fork_name, self.module_name);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_banner_shows_once() {
        let logger = ForkLogger::ignition("test");
        println!("\n{}\n                       {}\n", logger.ascii_art, logger.banner_label);
        assert!(logger.report_activation() && !logger.report_activation());
    }
}
