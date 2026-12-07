"""Named config presets (``strict`` / ``medium`` / ``loose`` / ``demo_lab``) and their exact difference from ``strict``.

A preset is a list of ``section.key: value`` overrides in ``config.yaml`` (``presets:``).  Rules:

* ``strict`` is the base settings and has **no** overrides.
* Only the sections in :data:`PRESET_ALLOWED_SECTIONS` (strategy filters and risk numbers) can be overridden.  The broker
  layer, the checklist's ``required_passes`` and the paths are out of reach.
* **The DEMO guard is not configuration.**  It lives in :mod:`gbpjpy_bot.broker.mt5_broker` and checks the account type
  at connect time and before every order; a preset cannot switch it off (there is no key for it, and the config model
  rejects unknown keys).
"""

from __future__ import annotations

from typing import Any, Sequence

from gbpjpy_bot.config import Config, apply_overrides

STRICT = "strict"

PRESET_ALLOWED_SECTIONS = frozenset(
    {
        "trend",
        "psy_zones",
        "m5_confirmation",
        "m1_trigger",
        "no_chase_rule",
        "stop_loss",
        "take_profit",
        "spread",
        "risk",
        "demo_run",  # dry-run paper limits only (live DEMO order caps stay on demo_run.max_* / risk_per_trade_pct)
    }
)
"""Config sections a preset may override."""

_IGNORED_IN_DIFF = ("presets",)


def validate_presets(cfg: Config) -> None:
    """Check every preset: ``strict`` exists without overrides, keys are allowed and valid, values pass validation.

    Raises:
        ValueError: with every problem found.
    """
    problems: list[str] = []
    if STRICT not in cfg.presets:
        problems.append(f"presets.{STRICT} is missing")
    elif cfg.presets[STRICT].overrides:
        problems.append(f"presets.{STRICT} must have no overrides (it is the current settings)")
    for name, preset in cfg.presets.items():
        for dotted in preset.overrides:
            section = dotted.split(".")[0]
            if section not in PRESET_ALLOWED_SECTIONS:
                problems.append(f"presets.{name}: '{dotted}' is not allowed (sections: {', '.join(sorted(PRESET_ALLOWED_SECTIONS))})")
        if any(p.startswith(f"presets.{name}:") for p in problems):
            continue
        try:
            apply_overrides(cfg, **{k.replace(".", "__"): v for k, v in preset.overrides.items()})
        except (KeyError, ValueError) as exc:
            problems.append(f"presets.{name}: invalid override ({type(exc).__name__}: {exc})")
    if problems:
        raise ValueError("invalid presets in config.yaml:\n  " + "\n  ".join(problems))


def preset_names(cfg: Config, *, ladder: bool = False) -> list[str]:
    """Names in config order, ``strict`` first; the single-relaxation ``ladder`` presets only when asked for."""
    return [STRICT] + [n for n, p in cfg.presets.items() if n != STRICT and (ladder or not p.ladder)]


def apply_preset(cfg: Config, name: str) -> Config:
    """``cfg`` with the overrides of preset ``name`` applied (``strict`` returns ``cfg`` itself).

    Raises:
        ValueError: for an unknown preset name.
    """
    if name not in cfg.presets:
        raise ValueError(f"unknown preset '{name}'; available: {', '.join(preset_names(cfg))}")
    overrides = cfg.presets[name].overrides
    if not overrides:
        return cfg
    return apply_overrides(cfg, **{k.replace(".", "__"): v for k, v in overrides.items()})


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def preset_diff(base: Config, other: Config) -> list[tuple[str, Any, Any]]:
    """Every setting whose value differs: ``(dotted key, base value, other value)``, computed from the real configs."""
    a = _flatten({k: v for k, v in base.model_dump(mode="python").items() if k not in _IGNORED_IN_DIFF})
    b = _flatten({k: v for k, v in other.model_dump(mode="python").items() if k not in _IGNORED_IN_DIFF})
    return [(key, a.get(key), b.get(key)) for key in sorted(set(a) | set(b)) if a.get(key) != b.get(key)]


def render_preset_diff(cfg: Config, names: Sequence[str] = (), *, ladder: bool = False) -> str:
    """Text table of what each preset changes against ``strict`` (default: the four main presets; ``ladder`` adds the experiments)."""
    chosen = list(names) or preset_names(cfg, ladder=ladder)
    lines = ["PRESETS - every setting that differs from 'strict' (computed from the resulting configs, not from the list of overrides)"]
    for name in chosen:
        diff = preset_diff(cfg, apply_preset(cfg, name))
        lines.append("")
        lines.append(f"{name}: {cfg.presets[name].description}")
        if not diff:
            lines.append("  (identical to strict)")
            continue
        width = max(len(k) for k, _, _ in diff)
        lines.append(f"  {'setting'.ljust(width)}  {'strict':>10}  {name:>10}")
        for key, old, new in diff:
            lines.append(f"  {key.ljust(width)}  {old!s:>10}  {new!s:>10}")
    hidden = [n for n in preset_names(cfg, ladder=True) if n not in chosen]
    if hidden:
        lines += ["", "(single-relaxation experiments not shown: " + ", ".join(hidden) + "; `presets --all` prints them)"]
    lines.append("")
    lines.append(
        "The DEMO guard is not a setting: the broker layer refuses every order on a non-demo account under any preset."
    )
    return "\n".join(lines)
