use gpui::{App, Context};
use ion_model::{ModelCapability, ModelKind};

use super::{BOOT_GRACE, IonStudioApp};
use crate::client::{ServedModel, TextRuntimeConfig};

impl IonStudioApp {
    pub(super) fn selected_model(&self) -> Option<&ServedModel> {
        self.models.iter().find(|m| m.id == self.selected_model_id)
    }

    pub(super) fn text_runtime_config(&self) -> Option<TextRuntimeConfig> {
        if self.selected_kind != ModelKind::Text {
            return None;
        }
        let d = self.drafts.get(&ModelKind::Text)?;
        Some(TextRuntimeConfig {
            context: Some(d.context_tokens),
            speculate: Some(d.speculate),
            preload_ple: Some(d.preload_ple),
        })
    }

    pub(super) fn text_engine_dirty(&self) -> bool {
        if self.selected_kind != ModelKind::Text || !self.is_selected_loaded() {
            return false;
        }
        let Some(d) = self.drafts.get(&ModelKind::Text) else {
            return false;
        };
        let live_spec = self.status.speculation_depth > 0;
        self.status.max_context != d.context_tokens
            || live_spec != d.speculate
            || self.status.preload_ple != d.preload_ple
    }

    pub(super) fn sync_text_engine_from_status(&mut self, force: bool) {
        if self.status.model_kind != Some(ModelKind::Text) {
            return;
        }
        if let Some(d) = self.drafts.get_mut(&ModelKind::Text)
            && (force || !d.text_engine_synced)
        {
            if self.status.max_context > 0 {
                d.context_tokens = self.status.max_context;
            }
            d.speculate = self.status.speculation_depth > 0;
            d.preload_ple = self.status.preload_ple;
            d.text_engine_synced = true;
        }
    }

    pub(super) fn is_selected_loaded(&self) -> bool {
        !self.selected_model_id.is_empty() && self.status.model_id == self.selected_model_id
    }

    pub(super) fn resident_model_id<'a>(&'a self, cx: &'a App) -> &'a str {
        match self.telemetry.read(cx).snapshot() {
            Some(snapshot) => snapshot
                .resident_model()
                .map_or("", |model| model.id.as_str()),
            None => &self.status.model_id,
        }
    }

    pub(super) fn resident_kind(&self, cx: &App) -> Option<ModelKind> {
        match self.telemetry.read(cx).snapshot() {
            Some(snapshot) => snapshot.resident_model().map(|model| model.kind),
            None => self.status.model_kind,
        }
    }

    pub(super) fn selected_has_capability(&self, cap: ModelCapability) -> bool {
        if let Some(m) = self.selected_model() {
            return m.has_capability(cap);
        }
        if self.is_selected_loaded() {
            return self.status.capabilities.contains(&cap);
        }
        false
    }

    pub(super) fn selected_supports_inputs(&self) -> bool {
        self.selected_model()
            .is_some_and(ServedModel::supports_input_images)
    }

    pub(super) fn first_model_of_kind(&self, kind: ModelKind) -> Option<String> {
        self.models
            .iter()
            .find(|m| m.kind.unwrap_or(ModelKind::Text) == kind)
            .map(|m| m.id.clone())
    }

    pub(super) fn switch_mode_ui(&mut self, kind: ModelKind, cx: &mut Context<Self>) {
        if self.selected_kind == kind {
            return;
        }
        let target_id = self
            .last_model_by_kind
            .get(&kind)
            .filter(|id| self.models.iter().any(|m| &m.id == *id))
            .cloned()
            .or_else(|| self.first_model_of_kind(kind));
        let Some(model_id) = target_id else {
            return;
        };
        self.select_model_ui(model_id, cx);
    }

    pub(super) fn select_model_ui(&mut self, model_id: String, cx: &mut Context<Self>) {
        self.show_model_menu = false;
        let Some(model) = self.models.iter().find(|m| m.id == model_id).cloned() else {
            return;
        };
        let next_kind = model.kind.unwrap_or(ModelKind::Text);
        let kind_changed = next_kind != self.selected_kind;
        self.selected_kind = next_kind;
        self.selected_model_id = model_id.clone();
        self.last_model_by_kind.insert(next_kind, model_id);
        self.draft_mut().sync_from_model(&model);
        if kind_changed {
            self.sync_inputs_from_draft(cx);
            self.keep_selection_in_view();
        }
        self.error_banner = None;
        cx.notify();
    }

    pub(super) fn is_booting(&self) -> bool {
        self.autostarted_at
            .is_some_and(|started| started.elapsed() < BOOT_GRACE)
    }
}
