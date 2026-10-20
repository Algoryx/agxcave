from typing import Callable, Literal
from dataclasses import dataclass

import agxSDK
import agxRender
from agxPythonModules.utils.environment import simulation, application


class JointOverlay(agxSDK.StepEventListener):
    @dataclass(frozen=True, slots=True)
    class Line:
        label: str
        value_fn: Callable[[], float | str] | None = None
        fmt: str | None = None
        kind: Literal["value", "header", "blank"] = "value"

    def __init__(
        self,
        start_row: int = 0,
        color: agxRender.Color | None = None,
        font_size: float | None = None,
    ):
        super().__init__()
        simulation().add(self)
        self._sd = application().getSceneDecorator()
        if font_size is not None:
            self._sd.setFontSize(font_size)
        self._color = (color or agxRender.Color.OrangeRed()).asVec4f()
        self._start_row = start_row
        self._lines: list[JointOverlay.Line] = []

    def add_line(
        self,
        label: str,
        value_fn: Callable[[], float | str],
        fmt: str | None = None,
    ) -> None:
        """Add a value line: 'label  value'."""
        self._lines.append(self.Line(label=label, value_fn=value_fn, fmt=fmt, kind="value"))

    def add_header(self, text: str) -> None:
        """Add a header line (no value)."""
        self._lines.append(self.Line(label=text, value_fn=None, fmt=None, kind="header"))

    def add_blank(self) -> None:
        """Add an empty spacer line."""
        self._lines.append(self.Line(label="", value_fn=None, fmt=None, kind="blank"))

    def clear(self) -> None:
        """Remove all lines from the overlay."""
        self._lines.clear()

    def pre(self, time):
        self._update()

    def _format_value(self, line: "JointOverlay.Line") -> str:
        assert line.value_fn is not None
        value = line.value_fn()
        if line.fmt is not None:
            return line.fmt.format(value)
        if isinstance(value, float):
            return f"{value: .4f}"
        return str(value)

    def _update(self) -> None:
        rendered: list[str] = []
        for line in self._lines:
            if line.kind == "blank":
                rendered.append("")
            elif line.kind == "header":
                rendered.append(line.label)
            else:
                val = self._format_value(line)
                rendered.append(f"{line.label:12s}  {val}")

        for i in range(max(6, len(rendered))):
            text = rendered[i] if i < len(rendered) else ""
            self._sd.setText(self._start_row + i, text, self._color)
