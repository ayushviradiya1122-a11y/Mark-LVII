"""Qt Image Studio surface; all provider work is delegated to the service worker."""
from __future__ import annotations

import shutil
from pathlib import Path

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QIcon, QImageReader, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from gui.style import px_font
from gui.theme import C
from modules.image_studio import MODEL_ID, get_manager
from modules.image_studio.manager import MAX_REFERENCES


class ImageStudioDialog(QDialog):
    operation_requested = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("JARVIS — Image Studio")
        self.setMinimumSize(900, 600)
        self.resize(1120, 760)
        self.setStyleSheet(f"""
            QDialog, QListWidget, QSpinBox, QDoubleSpinBox, QLineEdit {{
                background: {C.BG}; color: {C.TEXT}; border: 1px solid {C.PRI_DIM};
                border-radius: 3px; padding: 3px;
            }}
            QListWidget::item:selected {{ background: {C.PRI_GHO}; color: {C.WHITE}; }}
        """)
        self._reference_paths: list[str] = []
        self._selected_id: str | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        title = QLabel("IMAGE STUDIO")
        title.setFont(px_font(18))
        title.setStyleSheet(f"color: {C.PRI}; background: transparent;")
        root.addWidget(title)

        self._model_label = QLabel(
            f"{MODEL_ID}  ·  Workers Free only  ·  no paid fallback or model substitution"
        )
        self._model_label.setWordWrap(True)
        self._model_label.setFont(px_font(9))
        self._model_label.setStyleSheet(f"color: {C.TEXT_DIM}; background: transparent;")
        root.addWidget(self._model_label)

        limitations = QLabel(
            "Image edits are model-guided; exact text, logos, and transparent background "
            "removal are not guaranteed."
        )
        limitations.setWordWrap(True)
        limitations.setFont(px_font(9))
        limitations.setStyleSheet(f"color: {C.TEXT_DIM}; background: transparent;")
        root.addWidget(limitations)

        self._quota_label = QLabel()
        self._quota_label.setWordWrap(True)
        self._quota_label.setFont(px_font(9))
        self._quota_label.setStyleSheet(f"color: {C.TEXT_DIM}; background: transparent;")
        root.addWidget(self._quota_label)

        self._prompt = QTextEdit()
        self._prompt.setPlaceholderText(
            "Describe an image, or describe how to edit the selected image…"
        )
        self._prompt.setMaximumHeight(90)
        self._prompt.setFont(px_font(11))
        self._prompt.setStyleSheet(
            f"QTextEdit {{ color: {C.TEXT}; background: {C.BG}; "
            f"border: 1px solid {C.PRI_DIM}; border-radius: 5px; padding: 6px; }}"
        )
        root.addWidget(self._prompt)

        action_row = QHBoxLayout()
        self._width = QSpinBox()
        self._width.setRange(256, 1920)
        self._width.setSingleStep(64)
        self._width.setValue(1024)
        self._width.setPrefix("W ")
        self._height = QSpinBox()
        self._height.setRange(256, 1920)
        self._height.setSingleStep(64)
        self._height.setValue(1024)
        self._height.setPrefix("H ")
        action_row.addWidget(self._width)
        action_row.addWidget(self._height)
        self._guidance = QDoubleSpinBox()
        self._guidance.setRange(0, 100)
        self._guidance.setSingleStep(0.5)
        self._guidance.setValue(4.0)
        self._guidance.setPrefix("G ")
        self._guidance.setToolTip("Guidance scale; default 4.0")
        action_row.addWidget(self._guidance)
        self._seed = QLineEdit()
        self._seed.setPlaceholderText("Seed (optional)")
        self._seed.setMaximumWidth(110)
        self._seed.setMaxLength(10)
        self._seed.setToolTip("Optional non-negative seed")
        action_row.addWidget(self._seed)

        self._refs_label = QLabel("No reference images")
        self._refs_label.setFont(px_font(9))
        self._refs_label.setStyleSheet(f"color: {C.TEXT_DIM}; background: transparent;")
        action_row.addWidget(self._refs_label, stretch=1)
        self._add_ref_button = QPushButton("ADD REFERENCE")
        self._add_ref_button.clicked.connect(self._choose_references)
        action_row.addWidget(self._add_ref_button)
        clear_refs = QPushButton("CLEAR REFERENCES")
        clear_refs.clicked.connect(self._clear_references)
        action_row.addWidget(clear_refs)
        root.addLayout(action_row)

        operation_row = QHBoxLayout()
        self._generate_button = QPushButton("GENERATE")
        self._generate_button.clicked.connect(lambda: self._submit("generate"))
        operation_row.addWidget(self._generate_button)
        self._edit_button = QPushButton("EDIT SELECTED")
        self._edit_button.clicked.connect(lambda: self._submit("edit"))
        operation_row.addWidget(self._edit_button)
        self._variation_button = QPushButton("VARIATION")
        self._variation_button.clicked.connect(lambda: self._submit("variation"))
        operation_row.addWidget(self._variation_button)
        operation_row.addStretch()
        root.addLayout(operation_row)

        body = QSplitter(Qt.Orientation.Horizontal)
        self._gallery = QListWidget()
        self._gallery.setMinimumWidth(250)
        self._gallery.setIconSize(QSize(64, 64))
        self._gallery.currentItemChanged.connect(self._on_selection_changed)
        body.addWidget(self._gallery)

        preview = QWidget()
        preview_row = QHBoxLayout(preview)
        preview_row.setContentsMargins(6, 0, 0, 0)
        preview_row.setSpacing(8)
        self._before = self._preview_label("BEFORE / REFERENCE")
        self._after = self._preview_label("RESULT")
        preview_row.addWidget(self._before, stretch=1)
        preview_row.addWidget(self._after, stretch=1)
        body.addWidget(preview)
        body.setStretchFactor(0, 0)
        body.setStretchFactor(1, 1)
        root.addWidget(body, stretch=1)

        footer = QHBoxLayout()
        self._status = QLabel("Ready.")
        self._status.setWordWrap(True)
        self._status.setFont(px_font(9))
        self._status.setStyleSheet(f"color: {C.TEXT_DIM}; background: transparent;")
        footer.addWidget(self._status, stretch=1)
        self._cancel_button = QPushButton("CANCEL REQUEST")
        self._cancel_button.clicked.connect(lambda: self.operation_requested.emit({"operation": "cancel"}))
        footer.addWidget(self._cancel_button)
        refresh = QPushButton("REFRESH")
        refresh.clicked.connect(self.refresh_history)
        footer.addWidget(refresh)
        save = QPushButton("SAVE AS…")
        save.clicked.connect(self._save_selected)
        footer.addWidget(save)
        close = QPushButton("CLOSE")
        close.clicked.connect(self.hide)
        footer.addWidget(close)
        root.addLayout(footer)

        self._apply_button_style()
        self.refresh_history()

    def _apply_button_style(self) -> None:
        for button in self.findChildren(QPushButton):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFont(px_font(8))
            button.setStyleSheet(
                f"QPushButton {{ color: {C.PRI}; background: {C.PRI_GHO}; "
                f"border: 1px solid {C.PRI_DIM}; border-radius: 4px; padding: 6px 9px; }}"
                f"QPushButton:hover {{ color: {C.WHITE}; border-color: {C.PRI}; }}"
                f"QPushButton:disabled {{ color: {C.TEXT_DIM}; }}"
            )

    @staticmethod
    def _preview_label(caption: str) -> QLabel:
        label = QLabel(caption)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setMinimumSize(240, 260)
        label.setWordWrap(True)
        label.setFont(px_font(9))
        label.setStyleSheet(
            f"color: {C.TEXT_DIM}; background: {C.BG}; border: 1px solid {C.PRI_DIM};"
        )
        return label

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh_history()

    def refresh_history(self) -> None:
        manager = get_manager()
        items = manager.history()
        selected = manager.selected_image()
        wanted_id = selected.get("id") if selected else None
        self._gallery.blockSignals(True)
        self._gallery.clear()
        selected_item = None
        for image in items:
            prompt = (image.get("original_prompt") or "Image")[:64]
            created = str(image.get("created_at") or "").replace("T", " ")[:16]
            label = f"{image.get('image_type', 'image').upper()}  ·  {created}\n{prompt}"
            row = QListWidgetItem(label)
            row.setData(Qt.ItemDataRole.UserRole, image["id"])
            row.setSizeHint(QSize(230, 76))
            thumbnail_path = str(image.get("thumbnail_path") or "")
            if thumbnail_path and Path(thumbnail_path).is_file():
                row.setIcon(QIcon(thumbnail_path))
            self._gallery.addItem(row)
            if image["id"] == wanted_id:
                selected_item = row
        if selected_item is not None:
            self._gallery.setCurrentItem(selected_item)
        elif self._gallery.count():
            self._gallery.setCurrentRow(0)
        self._gallery.blockSignals(False)
        if self._gallery.currentItem() is not None:
            self._on_selection_changed(self._gallery.currentItem(), None)
        self._update_quota_label(manager.status())
        if not items:
            self._selected_id = None
            self._set_preview(self._before, QPixmap(), "No source image selected")
            self._set_preview(self._after, QPixmap(), "Generated images will appear here")

    def _update_quota_label(self, status: dict) -> None:
        if not status.get("credentials_configured"):
            message = (
                "Cloudflare credentials are not configured. Set CF_ACCOUNT_ID and "
                "CF_API_TOKEN in Windows environment variables, then restart JARVIS."
            )
        else:
            message = (
                f"Cloudflare Free allowance: 10,000 Neurons/day (account balance unavailable here). "
                f"JARVIS local estimate today: {status['local_estimated_neurons']:,} / "
                f"{status['local_safety_budget']:,} safety-budget Neurons. "
                "Actual usage is shared with other Workers AI activity."
            )
        self._quota_label.setText(message)

    def _choose_references(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Choose up to four reference images",
            "",
            "Images (*.png *.jpg *.jpeg *.webp)",
        )
        if not paths:
            return
        self._reference_paths = paths[:MAX_REFERENCES]
        extra = len(paths) - len(self._reference_paths)
        suffix = f" (+{extra} ignored)" if extra else ""
        names = ", ".join(Path(path).name for path in self._reference_paths)
        self._refs_label.setText(f"{len(self._reference_paths)} reference(s): {names}{suffix}")

    def _clear_references(self) -> None:
        self._reference_paths.clear()
        self._refs_label.setText("No reference images")

    def _submit(self, operation: str) -> None:
        prompt = self._prompt.toPlainText().strip()
        if operation in ("generate", "edit") and not prompt:
            QMessageBox.information(self, "Image Studio", "Enter an image description or edit request first.")
            return
        if operation in ("edit", "variation") and self._selected_id \
                and len(self._reference_paths) >= MAX_REFERENCES:
            QMessageBox.information(
                self, "Image Studio",
                "Editing uses the selected image as one reference. Choose at most three additional references.",
            )
            return
        request = {
            "operation": operation,
            "prompt": prompt,
            "width": self._width.value(),
            "height": self._height.value(),
            "guidance": self._guidance.value(),
            "reference_paths": list(self._reference_paths),
        }
        seed_text = self._seed.text().strip()
        if seed_text:
            if not seed_text.isdecimal() or int(seed_text) > 2**31 - 1:
                QMessageBox.information(
                    self, "Image Studio", "Seed must be a non-negative whole number."
                )
                return
            request["seed"] = int(seed_text)
        if self._selected_id and operation in ("edit", "variation"):
            request["image_id"] = self._selected_id
        self.operation_requested.emit(request)

    def apply_event(self, event: dict) -> None:
        event_type = event.get("type")
        if event_type == "progress":
            message = event.get("message") or event.get("status", "Working…")
            self._status.setText(str(message))
            self._update_quota_label(get_manager().status())
        elif event_type == "complete":
            image = event.get("image") or {}
            self._status.setText("Image completed and saved to the local Image Studio library.")
            self._prompt.clear()
            self._reference_paths.clear()
            self._refs_label.setText("No reference images")
            self.refresh_history()
            if image.get("id"):
                for index in range(self._gallery.count()):
                    row = self._gallery.item(index)
                    if row.data(Qt.ItemDataRole.UserRole) == image["id"]:
                        self._gallery.setCurrentItem(row)
                        break
        elif event_type == "failed":
            self._status.setText(str(event.get("message") or "Image request failed."))
            self.refresh_history()
        elif event_type == "history":
            self.refresh_history()
        elif event_type == "status":
            self._status.setText(str(event.get("message") or "Ready."))
        self._update_quota_label(get_manager().status())

    def _on_selection_changed(self, current, _previous) -> None:
        if current is None:
            return
        image_id = str(current.data(Qt.ItemDataRole.UserRole) or "")
        image = get_manager().get_image(image_id)
        if not image or image.get("status") != "complete":
            return
        if self._selected_id != image_id:
            get_manager().select_image(image_id)
            self._selected_id = image_id
        before_path = ""
        if image.get("parent_id"):
            parent = get_manager().get_image(image["parent_id"])
            before_path = (
                parent.get("thumbnail_path") or parent.get("file_path", "")
                if parent else ""
            )
        if not before_path and image.get("reference_paths"):
            before_path = image["reference_paths"][0]
        after_path = image.get("thumbnail_path") or image.get("file_path", "")
        self._set_preview(self._before, self._load_preview(before_path),
                          "No source image recorded")
        self._set_preview(self._after, self._load_preview(after_path),
                          "Saved image could not be loaded")

    @staticmethod
    def _load_preview(path: str) -> QPixmap:
        if not path:
            return QPixmap()
        reader = QImageReader(path)
        source_size = reader.size()
        if source_size.isValid():
            source_size.scale(QSize(640, 480), Qt.AspectRatioMode.KeepAspectRatio)
            reader.setScaledSize(source_size)
        image = reader.read()
        return QPixmap.fromImage(image) if not image.isNull() else QPixmap()

    @staticmethod
    def _set_preview(label: QLabel, pixmap: QPixmap, empty_text: str) -> None:
        label.setPixmap(QPixmap())
        if pixmap.isNull():
            label.setText(empty_text)
            return
        label.setText("")
        label.setPixmap(
            pixmap.scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        current = self._gallery.currentItem()
        if current is not None:
            self._on_selection_changed(current, None)

    def _save_selected(self) -> None:
        if not self._selected_id:
            QMessageBox.information(self, "Image Studio", "Select an image to export first.")
            return
        image = get_manager().get_image(self._selected_id)
        source = Path(image.get("file_path", "")) if image else None
        if not source or not source.is_file():
            QMessageBox.warning(self, "Image Studio", "The selected image is no longer available.")
            return
        target, _ = QFileDialog.getSaveFileName(
            self, "Export image", source.name, "PNG image (*.png)"
        )
        if not target:
            return
        destination = Path(target)
        if destination.suffix.lower() != ".png":
            destination = destination.with_suffix(".png")
        if destination.exists():
            answer = QMessageBox.question(
                self, "Replace existing file?",
                f"{destination.name} already exists. Replace it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            shutil.copy2(source, destination)
        except OSError as exc:
            QMessageBox.warning(
                self, "Image Studio", f"Could not export image ({type(exc).__name__})."
            )
            return
        self._status.setText(f"Exported image to {destination}")
