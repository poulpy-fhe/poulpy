"""Checks that `Capturing<B>` forwards every HAL method and constant that has a default.

The compiler enforces the items without a default. An item with one that `Capturing<B>` leaves out would run
the HAL default in place of the base backend's override, unreported, so every such item must be implemented:
in the impl itself or through the `@storage` arm of `impl_backend_from!`. Every extension point of
`poulpy-hal/src/oep/hal_impl.rs` but module creation must also be implemented for `Capturing<B>`.

Usage: python3 tools/check_capture_forwarding.py
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
HAL = ROOT / "poulpy-hal/src"
EXTENSION_POINTS = HAL / "oep/hal_impl.rs"
CAPTURE = ROOT / "poulpy-vhe/src/capture/backend"

# A `Capturing<B>` module is a reinterpreted module of `B`: it is never created on its own.
NOT_IMPLEMENTED = {"HalModuleImpl"}


def blank(src):
    """`src` with comments and string contents replaced by spaces, so that offsets are kept."""
    out, i, n = list(src), 0, len(src)
    while i < n:
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
        elif src[i] == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            i += 1
        else:
            i += 1
            continue
        for k in range(i, min(j, n)):
            if out[k] != "\n":
                out[k] = " "
        i = j + 1
    return "".join(out)


def closing(src, start, open_char="{", close_char="}"):
    """Index of the bracket that closes the one at `start`."""
    depth = 0
    for i in range(start, len(src)):
        depth += {open_char: 1, close_char: -1}.get(src[i], 0)
        if depth == 0:
            return i
    sys.exit(f"unbalanced {open_char} at offset {start}")


def items(body):
    """The functions and constants declared at the top level of `body`, each with whether it has a default."""
    found, depth, i = {}, 0, 0
    item = re.compile(r"\b(fn|const)\s+(\w+)")
    while i < len(body):
        c = body[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif depth == 0 and (m := item.match(body, i)) and (i == 0 or not (body[i - 1].isalnum() or body[i - 1] == "_")):
            end = m.end()
            while body[end] not in ";{=" or (m.group(1) == "fn" and body[end] == "="):
                end += 1
            found[m.group(2)] = body[end] != ";"
            i = end
            continue
        i += 1
    return found


def sources(path):
    return {p: blank(p.read_text()) for p in sorted(path.rglob("*.rs"))}


def trait_items(hal, name):
    """The items of the HAL trait `name`, or None if the HAL does not define it."""
    pattern = re.compile(rf"\bpub\s+(?:unsafe\s+)?trait\s+{name}\b")
    found = [(p, m) for p, src in hal.items() for m in pattern.finditer(src)]
    if not found:
        return None
    if len(found) > 1:
        sys.exit(f"trait {name} is defined more than once in poulpy-hal")
    path, m = found[0]
    src = hal[path]
    start = src.index("{", m.end())
    return items(src[start + 1 : closing(src, start)])


def storage_items(hal):
    """The items that the `@storage` arm of `impl_backend_from!` implements."""
    src = hal[HAL / "layouts/mod.rs"]
    arm = src.index("(@storage", src.index("macro_rules! impl_backend_from"))
    start = src.index("{", src.index("=>", arm))
    return set(items(src[start + 1 : closing(src, start)]))


def local_macros(capture):
    """For each macro of the capture backend, the positions of the arguments that name the functions it defines."""
    macros = {}
    for src in capture.values():
        for m in re.finditer(r"macro_rules!\s*(\w+)\s*\{", src):
            rules = src[m.end() : closing(src, m.end() - 1)]
            pattern_start = rules.index("(")
            pattern_end = closing(rules, pattern_start, "(", ")")
            expansion_start = rules.index("{", pattern_end)
            expansion = rules[expansion_start : closing(rules, expansion_start)]
            metavars = re.findall(r"\$(\w+)\s*:", rules[pattern_start:pattern_end])
            macros[m.group(1)] = [metavars.index(v) for v in re.findall(r"\bfn\s+\$(\w+)", expansion)]
    return macros


def macro_items(body, macros):
    """The functions that the invocations of local macros in `body` define."""
    names = set()
    for m in re.finditer(r"\b(\w+)!\s*\(", body):
        if m.group(1) not in macros:
            continue
        args = body[m.end() : closing(body, m.end() - 1, "(", ")")].split(",")
        names |= {args[i].strip() for i in macros[m.group(1)]}
    return names


def capturing_impls(capture):
    """The traits implemented for `Capturing<B>`, each with the items its impl defines."""
    impls = {}
    header = re.compile(r"\bimpl\s*<")
    for src in capture.values():
        # An arrow would read as a closing angle bracket.
        src = src.replace("->", "  ")
        for m in header.finditer(src):
            generics_end = closing(src, m.end() - 1, "<", ">")
            body_start = src.index("{", generics_end)
            head = src[generics_end + 1 : body_start]
            target = re.fullmatch(r"\s*([\w:]+)\s*(?:<.*>)?\s+for\s+Capturing\s*<\s*B\s*>\s*(?:where[\s\S]*)?", head, re.S)
            if not target:
                continue
            trait = target.group(1).split("::")[-1]
            body = src[body_start + 1 : closing(src, body_start)]
            impls.setdefault(trait, []).append(body)
    return impls


def main():
    hal, capture = sources(HAL), sources(CAPTURE)
    storage = storage_items(hal)
    impls = capturing_impls(capture)
    macros = local_macros(capture)
    errors, checked = [], 0

    for trait in re.findall(r"\bpub\s+unsafe\s+trait\s+(\w+)", hal[EXTENSION_POINTS]):
        if trait not in NOT_IMPLEMENTED and trait not in impls:
            errors.append(f"{trait} is not implemented for Capturing<B>")

    for trait, bodies in sorted(impls.items()):
        declared = trait_items(hal, trait)
        if declared is None:
            continue
        checked += 1
        defined = set()
        for body in bodies:
            defined |= set(items(body)) | macro_items(body, macros)
            if re.search(r"impl_backend_from!\s*\(\s*@storage", body):
                defined |= storage
        for name, has_default in sorted(declared.items()):
            if has_default and name not in defined:
                errors.append(f"Capturing<B> keeps the HAL default of {trait}::{name}: forward it to B")

    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if errors:
        sys.exit(1)
    print(f"Capturing<B> forwards every defaulted item of its {checked} HAL traits.")


if __name__ == "__main__":
    main()
