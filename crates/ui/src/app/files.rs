use std::fs;
use std::sync::Arc;

use anyhow::Context as _;

use gpui::{ClipboardItem, Context};
use ion_engine::WorkflowArtifact;
use ion_model::{ModelCapability, ModelKind};

use super::{BgUpdate, IonStudioApp};
use crate::client::ServedModel;
use crate::draft::ModeDraft;
use crate::draft::attachment_limit;
use crate::workflow::{AttachedImage, decode_render_image};

impl IonStudioApp {
    pub(super) fn attach_image_dialog(&mut self, cx: &mut Context<Self>) {
        if self.file_dialog_open || !self.can_attach(cx) {
            return;
        }
        self.file_dialog_open = true;
        let kind = self.selected_kind;
        let inbox = Arc::clone(&self.inbox);
        std::thread::spawn(move || {
            let result = rfd::FileDialog::new()
                .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
                .pick_file()
                .map(|path| {
                    let bytes = fs::read(&path).context("Cannot read image")?;
                    let dims = ion_engine::media::codec::inspect_image_dimensions(&bytes)
                        .context("Invalid image")?;
                    let preview = decode_render_image(&bytes);
                    anyhow::ensure!(preview.is_some(), "Cannot decode image");
                    let label = path.file_name().and_then(|s| s.to_str()).unwrap_or("image");
                    Ok(AttachedImage {
                        label: label.to_owned(),
                        png_bytes: Arc::new(bytes),
                        dims,
                        preview,
                        source_node_id: None,
                    })
                })
                .transpose()
                .map_err(|error: anyhow::Error| format!("{error:#}"));
            inbox
                .lock()
                .unwrap()
                .push(BgUpdate::AttachmentPicked { kind, result });
        });
        cx.notify();
    }

    pub(super) fn finish_attachment(
        &mut self,
        kind: ModelKind,
        result: Result<Option<AttachedImage>, String>,
    ) {
        self.file_dialog_open = false;
        let attachment = match result {
            Ok(Some(attachment)) => attachment,
            Ok(None) => return,
            Err(error) => {
                self.error_banner = Some(error);
                return;
            }
        };
        let max = self
            .last_model_by_kind
            .get(&kind)
            .and_then(|id| self.models.iter().find(|model| &model.id == id))
            .map_or(0, attachment_limit);
        let Some(draft) = self.drafts.get_mut(&kind) else {
            return;
        };
        if draft.attached.len() >= max {
            self.error_banner = Some(attachment_limit_message(max));
            return;
        }
        draft.attached.push(attachment);
        self.error_banner = None;
    }

    fn can_attach(&mut self, cx: &mut Context<Self>) -> bool {
        let max = self.selected_model().map_or(0, attachment_limit);
        if self.draft().attached.len() < max {
            return true;
        }
        self.error_banner = Some(attachment_limit_message(max));
        cx.notify();
        false
    }

    fn build_attachment_from_selected(&self) -> Option<AttachedImage> {
        let item = self.session.selected()?;
        let (raw_bytes, preview, label) = if !item.video_frames.is_empty() {
            let idx = self.video_frame_idx.min(item.video_frames.len() - 1);
            (
                Arc::new(item.video_frames.encoded(idx)?.to_vec()),
                self.video_cache.frame(&item.id, idx).cloned(),
                format!("{}_f{}.jpg", item.id, idx + 1),
            )
        } else {
            let png = item.preview_png.clone()?;
            (png, item.preview_image.clone(), format!("{}.png", item.id))
        };
        let dims = ion_engine::media::codec::inspect_image_dimensions(&raw_bytes).unwrap_or((0, 0));
        Some(AttachedImage {
            label,
            png_bytes: raw_bytes,
            dims,
            preview,
            source_node_id: Some(item.id.clone()),
        })
    }

    pub(super) fn use_selected_as_input(&mut self, cx: &mut Context<Self>) {
        if !self.can_attach(cx) {
            return;
        }
        let Some(att) = self.build_attachment_from_selected() else {
            return;
        };
        let label = att.label.clone();
        self.draft_mut().attached.push(att);
        self.error_banner = None;
        self.set_toast(format!("Attached {label}"));
        cx.notify();
    }

    pub(super) fn input_video_model(&self) -> Option<&ServedModel> {
        let last = self.last_model_by_kind.get(&ModelKind::Video);
        self.models
            .iter()
            .filter(|model| model.kind == Some(ModelKind::Video) && model.supports_input_images())
            .min_by_key(|model| Some(&model.id) != last)
    }

    pub(super) fn can_set_last_frame(&self) -> bool {
        self.input_video_model()
            .is_some_and(|model| model.has_capability(ModelCapability::FirstLastFrame))
            && self
                .drafts
                .get(&ModelKind::Video)
                .is_some_and(|draft| !draft.attached.is_empty())
    }

    pub(super) fn use_image_as_keyframe(&mut self, last: bool, cx: &mut Context<Self>) {
        if last && !self.can_set_last_frame() {
            return;
        }
        let Some(video_model_id) = self.input_video_model().map(|model| model.id.clone()) else {
            return;
        };
        let Some(att) = self.build_attachment_from_selected() else {
            return;
        };
        let label = att.label.clone();
        let video_draft = self
            .drafts
            .entry(ModelKind::Video)
            .or_insert_with(|| ModeDraft::for_kind(ModelKind::Video));
        let index = usize::from(last);
        if let Some(frame) = video_draft.attached.get_mut(index) {
            *frame = att;
        } else {
            video_draft.attached.push(att);
        }
        self.select_model_ui(video_model_id, cx);
        let role = if last { "last frame" } else { "first frame" };
        self.set_toast(format!("Set {label} as {role}"));
        cx.notify();
    }

    pub(super) fn reuse_selected_prompt(&mut self, cx: &mut Context<Self>) {
        let Some(item) = self.session.selected() else {
            return;
        };
        let prompt = item.prompt.clone();
        let neg = item.negative_prompt.clone().unwrap_or_default();
        let seed_str = item.seed.map_or_else(String::new, |s| s.to_string());
        {
            let d = self.draft_mut();
            d.prompt.clone_from(&prompt);
            d.negative_prompt = neg.clone();
            if !seed_str.is_empty() {
                d.seed_text = seed_str.clone();
            }
        }
        self.prompt_input
            .update(cx, |ti, cx| ti.set_text(prompt, cx));
        self.negative_input
            .update(cx, |ti, cx| ti.set_text(neg, cx));
        if !seed_str.is_empty() {
            self.seed_input
                .update(cx, |ti, cx| ti.set_text(seed_str, cx));
        }
        self.set_toast("Loaded prompt & seed into composer");
        cx.notify();
    }

    pub(super) fn copy_selected_prompt(&mut self, cx: &mut Context<Self>) {
        let Some(item) = self.session.selected() else {
            return;
        };
        cx.write_to_clipboard(ClipboardItem::new_string(item.prompt.clone()));
        self.set_toast("Copied prompt");
        cx.notify();
    }

    pub(super) fn reuse_selected_seed(&mut self, cx: &mut Context<Self>) {
        let Some(seed) = self.session.selected().and_then(|s| s.seed) else {
            return;
        };
        let seed_str = seed.to_string();
        self.draft_mut().seed_text = seed_str.clone();
        self.seed_input
            .update(cx, |ti, cx| ti.set_text(seed_str, cx));
        self.set_toast(format!("Seed set to {seed}"));
        cx.notify();
    }

    pub(super) fn save_selected_output(&mut self, cx: &mut Context<Self>) {
        if self.file_dialog_open {
            return;
        }
        let Some(item) = self.session.selected() else {
            return;
        };
        let Some(url) = item.artifact_url.clone() else {
            return;
        };
        let audio_url = item.audio_url.clone();
        let (ext, filter_name) = match item.artifact {
            WorkflowArtifact::Video { .. } => ("avi", "MJPEG AVI Video"),
            WorkflowArtifact::Mesh { .. } => ("glb", "glTF Binary"),
            _ => ("png", "PNG Image"),
        };
        let file_name = format!("{}.{ext}", item.id);
        let client = self.client.clone();
        let inbox = Arc::clone(&self.inbox);
        self.file_dialog_open = true;
        std::thread::spawn(move || {
            let dest = rfd::FileDialog::new()
                .add_filter(filter_name, &[ext])
                .set_file_name(file_name)
                .save_file();
            let result = dest
                .map(|dest| {
                    let bytes = client.download_artifact(&url).context("Download failed")?;
                    fs::write(&dest, bytes).context("Write failed")?;
                    if let Some(audio_url) = audio_url {
                        let saved = format!("Saved {}. Audio export failed", dest.display());
                        let wav = client
                            .download_artifact(&audio_url)
                            .with_context(|| saved.clone())?;
                        fs::write(dest.with_extension("wav"), wav).with_context(|| saved)?;
                    }
                    Ok(format!("Saved {}", dest.display()))
                })
                .transpose()
                .map_err(|error: anyhow::Error| format!("{error:#}"));
            inbox.lock().unwrap().push(BgUpdate::SaveFinished(result));
        });
        cx.notify();
    }
}

fn attachment_limit_message(max: usize) -> String {
    if max == 0 {
        return "This model does not accept attached images".to_owned();
    }
    format!("At most {max} attached images are supported for this model")
}
