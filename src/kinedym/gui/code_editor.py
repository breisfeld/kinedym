"""Qt source editor with prefix completion for partially written Kinedym models."""

from __future__ import annotations

import re
from typing import override

from PySide6.QtCore import QEvent, QRect, QStringListModel, Qt, Signal
from PySide6.QtGui import (
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QResizeEvent,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import QCompleter, QListView, QPlainTextEdit, QWidget

from kinedym.distributions import FORWARD_DISTRIBUTIONS
from kinedym.dsl_syntax import COMPLETION_ROLES, EDITOR_KEYWORDS
from kinedym.editor_symbols import ObservationScope, imported_observation_scopes
from kinedym.forcing import FORCING_NAMES
from kinedym.lexer.scanner import lex
from kinedym.lexer.tokens import TokenKind
from kinedym.math_builtins import MATH_BUILTIN_NAMES
from kinedym.pk_metrics import METRIC_FUNCTION_NAMES
from kinedym.source import SourceFile

FUNCTIONS = (
    MATH_BUILTIN_NAMES
    | METRIC_FUNCTION_NAMES
    | FORCING_NAMES
    | FORWARD_DISTRIBUTIONS.keys()
    | frozenset(
        [
            "convert",
            "max",
            "min",
            "select",
            "spikes",
            "piecewise",
            "nuts",
            "hmc",
            "random_hmc",
            "random_walk",
            "demetropolisz",
            "import",
            "normal",
            "lognormal",
            "proportional",
            "combined",
            "binomial",
            "bernoulli",
            "poisson",
            "time_series",
            "facet_time_series",
            "monte_carlo_interval",
            "scipy",
            "cvodes",
            "lsoda",
        ]
    )
)


def _is_code(prefix: str) -> bool:
    quoted = False
    escaped = False
    brackets = 0
    for char in prefix:
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif not quoted:
            if char == "#":
                return False
            if char == "[":
                brackets += 1
            elif char == "]":
                brackets = max(0, brackets - 1)
    return not quoted and brackets == 0


def _completion_role(prefix: str) -> str | None:
    return next(
        (
            name
            for name, role in COMPLETION_ROLES.items()
            if re.search(role.prefix, prefix)
        ),
        None,
    )


def _names_for_role(source: str, role: str) -> frozenset[str]:
    pattern = COMPLETION_ROLES[role].declarations
    return frozenset(
        match[1]
        for line in source.splitlines()
        for match in re.finditer(pattern, line.split("#", 1)[0])
    )


class _LineNumberGutter(QWidget):
    def __init__(self, editor: SourceCodeEditor) -> None:
        super().__init__(editor)
        self._editor = editor

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        self._editor.paint_line_numbers(self, event.rect())


class _KdymHighlighter(QSyntaxHighlighter):
    """Color only keyword tokens and comments from the DSL scanner."""

    def __init__(self, editor: QPlainTextEdit) -> None:
        self._editor = editor
        super().__init__(editor.document())

    @override
    def highlightBlock(self, text: str) -> None:
        keyword = QTextCharFormat()
        keyword.setForeground(self._editor.palette().link())
        keyword.setFontWeight(700)
        tokens = lex(SourceFile("<editor>", text)).value or ()
        end = 0
        for token in tokens:
            if token.kind == TokenKind.EOF:
                break
            end = token.span.end.offset
            if token.kind == TokenKind.IDENT and token.text in EDITOR_KEYWORDS:
                start = len(text[: token.span.start.offset].encode("utf-16-le")) // 2
                self.setFormat(start, len(token.text), keyword)
        comment_at = text.find("#", end)
        if comment_at >= 0:
            comment = QTextCharFormat()
            comment.setFontItalic(True)
            start = len(text[:comment_at].encode("utf-16-le")) // 2
            self.setFormat(
                start, len(text[comment_at:].encode("utf-16-le")) // 2, comment
            )


class SourceCodeEditor(QPlainTextEdit):
    """Display DSL source with one number for each document line."""

    edit_state_changed = Signal()

    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.line_numbers = _LineNumberGutter(self)
        self._highlighter = _KdymHighlighter(self)
        self.blockCountChanged.connect(self._layout_gutter)
        self.updateRequest.connect(self._update_gutter)
        self.copyAvailable.connect(self._notify_edit_state)
        self.undoAvailable.connect(self._notify_edit_state)
        self.redoAvailable.connect(self._notify_edit_state)
        self.setPlainText(text)
        self._layout_gutter()

    def _notify_edit_state(self, _available: bool) -> None:
        self.edit_state_changed.emit()

    def _layout_gutter(self) -> None:
        metrics = self.fontMetrics()
        padding = metrics.horizontalAdvance(" ") * 2
        digits = len(str(self.blockCount()))
        width = metrics.horizontalAdvance("9" * digits) + padding
        if self.viewportMargins().left() != width:
            self.setViewportMargins(width, 0, 0, 0)
        viewport = self.viewport().geometry()
        self.line_numbers.setGeometry(
            self.contentsRect().left(), viewport.top(), width, viewport.height()
        )

    def _update_gutter(self, rect: QRect, dy: int) -> None:
        if dy:
            self.line_numbers.scroll(0, dy)
        else:
            self.line_numbers.update(
                0, rect.y(), self.line_numbers.width(), rect.height()
            )
        if rect.contains(self.viewport().rect()):
            self._layout_gutter()

    @override
    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._layout_gutter()

    @override
    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._layout_gutter()
        elif event.type() == QEvent.Type.PaletteChange:
            self._highlighter.rehighlight()
            self.line_numbers.update()
        elif event.type() == QEvent.Type.ReadOnlyChange:
            self.edit_state_changed.emit()

    def paint_line_numbers(self, gutter: QWidget, damage: QRect) -> None:
        palette = self.palette()
        metrics = self.fontMetrics()
        inset = metrics.horizontalAdvance(" ")
        painter = QPainter(gutter)
        painter.setFont(self.font())
        painter.fillRect(damage, palette.alternateBase())
        painter.setPen(palette.text().color())
        block = self.firstVisibleBlock()
        offset = self.contentOffset()
        while block.isValid():
            box = self.blockBoundingGeometry(block).translated(offset)
            if box.top() > damage.bottom():
                break
            if block.isVisible() and box.bottom() >= damage.top():
                painter.drawText(
                    0,
                    round(box.top()),
                    gutter.width() - inset,
                    metrics.height(),
                    Qt.AlignmentFlag.AlignRight,
                    str(block.blockNumber() + 1),
                )
            block = block.next()
        painter.end()


class CompletingCodeEditor(SourceCodeEditor):
    """Complete words without requiring a successful parse of the document."""

    def __init__(self, filename: str) -> None:
        super().__init__()
        self.filename = filename
        self._observation_buffer: tuple[str, list[str]] | None = None
        self._observation_scopes: tuple[ObservationScope, ...] = ()
        self.setTabChangesFocus(False)
        self.setTabStopDistance(self.fontMetrics().horizontalAdvance(" ") * 4)
        self.setToolTip(
            "Code suggestions: Ctrl+Space. Accept: Tab or Enter. Dismiss: Esc."
        )
        self.completion_model = QStringListModel(self)
        self.completer = QCompleter(self.completion_model, self)
        self.completion_popup = QListView(self)
        self.completion_popup.setAccessibleName("Code suggestions")
        self.completer.setPopup(self.completion_popup)
        self.completer.setWidget(self)
        self.completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.completer.setCaseSensitivity(Qt.CaseSensitivity.CaseSensitive)
        self.completer.activated.connect(self._insert_completion)
        self.cursorPositionChanged.connect(self.completion_popup.hide)
        self.textChanged.connect(self.completion_popup.hide)

    def _line_prefix(self) -> str:
        cursor = self.textCursor()
        cursor.movePosition(
            QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor
        )
        return cursor.selectedText()

    def _prefix(self) -> str:
        line = self._line_prefix()
        pattern = r"[^\W\d]\w*(?:\.\w*)*$" if _completion_role(line) else r"[^\W\d]\w*$"
        match = re.search(pattern, line)
        return "" if match is None else match[0]

    def _suffix(self, *, qualified: bool) -> str:
        cursor = self.textCursor()
        cursor.movePosition(
            QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor
        )
        match = re.match(r"[\w.]*" if qualified else r"\w*", cursor.selectedText())
        return "" if match is None else match[0]

    def show_completions(self, *, automatic: bool = False) -> None:
        """Refresh candidates, including identifiers from an incomplete document."""
        popup = self.completion_popup
        prefix = self._prefix()
        if (
            self.isReadOnly()
            or self.textCursor().hasSelection()
            or not _is_code(self._line_prefix())
            or (automatic and len(prefix) < 2)
        ):
            popup.hide()
            return
        role = _completion_role(self._line_prefix())
        text = self.toPlainText()
        if role is None:
            scanned = lex(SourceFile("<editor>", text))
            names = {
                token.text
                for token in scanned.value or ()
                if token.kind == TokenKind.IDENT and token.text != prefix
            }
            candidates = EDITOR_KEYWORDS | FUNCTIONS | names
        else:
            candidates = _names_for_role(text, role)
            if role == "observation" and "use" in text:
                line = self.textCursor().blockNumber()
                lines = text.split("\n")
                lines[line] = ""
                key = (self.filename, lines)
                if not automatic or key != self._observation_buffer:
                    self._observation_scopes = imported_observation_scopes(
                        SourceFile(self.filename, text)
                    )
                    self._observation_buffer = key
                for scope in self._observation_scopes:
                    if scope.start_line <= line + 1 <= scope.end_line:
                        candidates = scope.names
                        break
        if prefix in candidates and any(
            name != prefix and name.startswith(prefix) for name in candidates
        ):
            candidates = candidates - {prefix}
        existing_word = (
            prefix + self._suffix(qualified=role is not None) if prefix else ""
        )
        self.completion_model.setStringList(
            sorted(candidates, key=lambda name: (name != existing_word, name))
        )
        self.completer.setCompletionPrefix(prefix)
        if self.completer.completionCount() == 0:
            popup.hide()
            return
        popup.setCurrentIndex(self.completer.completionModel().index(0, 0))
        rectangle = self.cursorRect()
        rectangle.setWidth(
            popup.sizeHintForColumn(0) + popup.verticalScrollBar().sizeHint().width()
        )
        self.completer.complete(rectangle)

    def _insert_completion(self, completion: str) -> None:
        if self.isReadOnly():
            return
        cursor = self.textCursor()
        prefix = self._prefix()
        qualified = _completion_role(self._line_prefix()) is not None
        suffix = self._suffix(qualified=qualified) if prefix or qualified else ""
        # Cursor movement counts characters, avoiding Python/Qt UTF-16 offsets.
        cursor.movePosition(QTextCursor.MoveOperation.PreviousCharacter, n=len(prefix))
        cursor.movePosition(
            QTextCursor.MoveOperation.NextCharacter,
            QTextCursor.MoveMode.KeepAnchor,
            len(prefix) + len(suffix),
        )
        cursor.insertText(completion)
        self.setTextCursor(cursor)
        self.completion_popup.hide()

    @override
    def keyPressEvent(self, event: QKeyEvent) -> None:
        popup = self.completion_popup
        if popup.isVisible():
            if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                step = 1 if event.key() == Qt.Key.Key_Down else -1
                model = self.completer.completionModel()
                row = (popup.currentIndex().row() + step) % model.rowCount()
                popup.setCurrentIndex(model.index(row, 0))
                event.accept()
                return
            if event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Return, Qt.Key.Key_Enter):
                completion = popup.currentIndex().data()
                if isinstance(completion, str):
                    self._insert_completion(completion)
                event.accept()
                return
            if event.key() == Qt.Key.Key_Escape:
                popup.hide()
                event.accept()
                return
        if (
            event.key() == Qt.Key.Key_Space
            and event.modifiers() == Qt.KeyboardModifier.ControlModifier
        ):
            self.show_completions()
            event.accept()
            return
        super().keyPressEvent(event)
        if (
            event.text()
            and (event.text().isalnum() or event.text() == "_")
            and not event.modifiers()
            & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)
        ) or event.key() == Qt.Key.Key_Backspace:
            self.show_completions(automatic=True)
        else:
            popup.hide()
