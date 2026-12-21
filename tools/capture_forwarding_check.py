#!/usr/bin/env python3
"""Checks that `Capturing<B>` forwards every HAL method and constant that has a default, and that its forwards pass
their parameters in order.

The compiler enforces the items without a default. An item with one that `Capturing<B>` leaves out would run
the HAL default in place of the base backend's override, unreported, so every such item must be implemented:
in the impl itself or through the `@storage` arm of `impl_backend_from!`. Every extension point of
`poulpy-hal/src/oep/hal_impl.rs` must also be implemented for `Capturing<B>`, except `HalModuleImpl`: a
capturing module is a view of a module of `B`, which creates it and synchronizes the work submitted through it.

Each function of these impls, and of the forwarding macros of the capture backend, calls the item of the same
name of `B`, or the kernel of that name in `tapped.rs`, with its own parameters in order, and each constant is the
constant of that name of `B`. An argument may only reinterpret the module or the scratch, retag a container, take
a view of it or name a binding of one of these. What a function does besides that call, the bodies of `tapped.rs` and the values are not checked here:
`vhe_capture_test_suite!` runs the parity tests of `poulpy-hal` with each registered backend as the reference and a
capturing view of its module as the backend under test.

Usage: python3 tools/capture_forwarding_check.py [--self-test]

`--self-test` runs the check on mutated copies of the sources instead: it fails unless the check refuses each
faulty copy and accepts each valid one.
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
HAL = ROOT / "poulpy-hal/src"
EXTENSION_POINTS = HAL / "oep/hal_impl.rs"
CAPTURE = ROOT / "poulpy-vhe/src/capture/backend"
FORWARD = CAPTURE / "forward.rs"

# A `Capturing<B>` module is a reinterpreted module of `B`: it is never created on its own.
NOT_IMPLEMENTED = {"HalModuleImpl"}
# These are outside the unsafe HAL operation families in hal_impl.rs.
ADDITIONAL_TRAITS = {
    "Backend", "HalSamplingPrngs", "MaxBase2k", "ScratchWorkers",
    "VecZnxBigLayoutCompatible", "VecZnxDftLayoutCompatible", "SvpPPolLayoutCompatible",
    "VmpPMatLayoutCompatible", "CnvPVecLayoutCompatible",
}
NON_HAL = {"PartialEq", "Eq"}
CONDITIONAL = re.compile(r"#\s*\[\s*cfg(?:_attr)?\s*\(")
RAW_STRING = re.compile(r'b?r(#*)"')
# A lifetime has no closing quote, so it is not a literal.
CHAR = re.compile(r"b?'(?:\\(?:u\{[0-9A-Fa-f_]{1,6}\}|x[0-9A-Fa-f]{2}|[^\n])|[^\\'\n])'")
# `B` as the trait whose item is called, `B` itself, or the kernels of `tapped.rs`.
CALLEE = r"(?:<\s*B\s+as\s+[\w:]+\s*(?:<[^<>]*>)?\s*>|\bB|\btapped)\s*::\s*"
TURBOFISH = r"(?:::\s*<[^<>]*(?:<[^<>]*>[^<>]*)*>\s*)?"
# What an argument may do to the parameter it passes on.
VIEWS = [
    re.compile(r"&\s*mut\s+(.+)", re.S),
    re.compile(r"&\s*(.+)", re.S),
    re.compile(r"retag\s*::\s*\w+\s*\((.+)\)", re.S),
    re.compile(r"(.+?)\s*\.\s*(?:to_backend_mut|to_backend_ref)\s*\(\s*\)", re.S),
    re.compile(r"(.+?)\s*\.\s*reinterpret\s*(?:::\s*<\s*B\s*>\s*)?\(\s*\)", re.S),
    re.compile(r"(.+?)\s*\.\s*borrow\s*\(\s*\)\s*\.\s*into_backend\s*::\s*<\s*B\s*>\s*\(\s*\)", re.S),
]


class Refused(Exception):
    """The sources use a construct this check cannot read."""


def word(c):
    return c.isalnum() or c == "_"


def blank(src):
    """`src` with comments and the contents of string and character literals replaced by spaces, so that offsets
    are kept."""
    out, i, n = list(src), 0, len(src)
    while i < n:
        c = src[i]
        starts_token = i == 0 or not word(src[i - 1])
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
        elif src.startswith("/*", i):
            j, depth = i + 2, 1
            while j < n and depth:
                if src.startswith("/*", j):
                    depth += 1
                    j += 2
                elif src.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            if depth:
                raise Refused(f"unclosed comment at offset {i}")
        elif c in "br" and starts_token and (raw := RAW_STRING.match(src, i)):
            marker = '"' + raw.group(1)
            j = src.find(marker, raw.end())
            if j < 0:
                raise Refused(f"unclosed raw string at offset {i}")
            j += len(marker)
        elif c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            j += 1
        elif (c == "'" or c == "b" and starts_token) and (char := CHAR.match(src, i)):
            j = char.end()
        else:
            i += 1
            continue
        for k in range(i, min(j, n)):
            if out[k] != "\n":
                out[k] = " "
        i = j
    return "".join(out)


def closing(src, start, open_char="{", close_char="}"):
    """Index of the bracket that closes the one at `start`."""
    depth = 0
    for i in range(start, len(src)):
        depth += {open_char: 1, close_char: -1}.get(src[i], 0)
        if depth == 0:
            return i
    raise Refused(f"unbalanced {open_char} at offset {start}")


def top_level_words(body):
    """The offsets of `body` outside any brace where a word starts."""
    depth = 0
    for i, c in enumerate(body):
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif depth == 0 and word(c) and (i == 0 or not word(body[i - 1])):
            yield i


def split(text, angles=False):
    """`text` split at its commas outside brackets, closure parameters and, with `angles`, angle brackets.
    Outside `angles` only the generic arguments of a turbofish count as angle brackets."""
    parts, depth, angle, start, closure, i = [], 0, 0, 0, False, 0
    while i < len(text):
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif depth == 0 and text.startswith("::<", i):
            angle += 1
            i += 3
            continue
        elif depth == 0 and c == "<" and (angle or angles):
            angle += 1
        elif depth == 0 and c == ">" and (angle or angles):
            angle -= 1
        elif depth == 0 and not angle and c == "|" and (closure or text[start:i].strip() in ("", "move")):
            closure = not closure
        elif depth == 0 and not angle and not closure and c == ",":
            parts.append(text[start:i])
            start = i + 1
        i += 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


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
        elif depth == 0 and (m := item.match(body, i)) and (i == 0 or not word(body[i - 1])):
            end = m.end()
            while body[end] not in ";{=" or (m.group(1) == "fn" and body[end] == "="):
                if body[end] in "([":
                    end = closing(body, end, body[end], {"(": ")", "[": "]"}[body[end]])
                end += 1
            found[m.group(2)] = body[end] != ";"
            i = end
            continue
        i += 1
    return found


def functions(body):
    """The functions defined at the top level of `body`, each as its name, parameter names and body."""
    found = []
    header = re.compile(r"\bfn\s+(\$?\w+)\s*")
    skip_to = 0
    for i in top_level_words(body):
        if i < skip_to or not (m := header.match(body, i)):
            continue
        j = m.end()
        if body[j] == "<":
            j = closing(body, j, "<", ">") + 1
        while body[j].isspace():
            j += 1
        if body[j] != "(":
            raise Refused(f"cannot read the parameters of {m.group(1)}")
        params_end = closing(body, j, "(", ")")
        start = body.index("{", params_end)
        if ";" in body[params_end:start]:
            skip_to = params_end
            continue
        end = closing(body, start)
        params = [re.sub(r"^mut\s+", "", p.split(":")[0].strip()) for p in split(body[j + 1 : params_end], angles=True)]
        found.append((m.group(1), params, body[start + 1 : end]))
        skip_to = end + 1
    return found


def argument(text, aliases):
    """The parameter that `text` passes on, through the views an argument may take."""
    text = text.strip()
    while True:
        for view in VIEWS:
            if m := view.fullmatch(text):
                text = m.group(1).strip()
                break
        else:
            return aliases.get(text, text)


def forward_errors(where, name, params, body):
    """Whether the function `name` calls the item of its name with its parameters in order, as errors."""
    call = re.search(CALLEE + re.escape(name) + r"\s*" + TURBOFISH + r"\(", body)
    if not call:
        return [f"{where}: {name} calls no item {name} of B or of tapped"]
    # A binding of a parameter, through the views an argument may take, stands for that parameter.
    aliases = {}
    for let in re.finditer(r"\blet\s+(?:mut\s+)?(\w+)\s*(?::[^=;]+)?=([^;]+);", body):
        if (source := argument(let.group(2), aliases)) in params:
            aliases[let.group(1)] = source
    args = [argument(a, aliases) for a in split(body[call.end() : closing(body, call.end() - 1, "(", ")")])]
    if args != params:
        return [f"{where}: {name} passes ({', '.join(args)}) for its parameters ({', '.join(params)})"]
    return []


def constant_errors(where, body):
    """Whether each constant at the top level of `body` is the constant of its name of `B`, as errors."""
    errors, constant = [], re.compile(r"\bconst\s+(\w+)\s*:[^=;]*=([^;]*);")
    for i in top_level_words(body):
        if m := constant.match(body, i):
            if not re.fullmatch(r"\s*" + CALLEE + re.escape(m.group(1)) + r"\s*", m.group(2)):
                errors.append(f"{where}: constant {m.group(1)} is not the constant {m.group(1)} of B")
    return errors


def top_level_macros(body):
    """The macros invoked at the top level of `body`, each with the offset of its opening bracket."""
    invocation = re.compile(r"\b(\w+)!\s*([({\[])")
    return [(m.group(1), m.end() - 1) for i in top_level_words(body) if (m := invocation.match(body, i))]


def macro_arguments(body, start):
    """The arguments of the macro invocation whose opening bracket is at `start`."""
    open_char = body[start]
    close_char = {"(": ")", "[": "]", "{": "}"}[open_char]
    return split(body[start + 1 : closing(body, start, open_char, close_char)])


def trait_index(hal):
    """Where the HAL defines each trait."""
    found = {}
    for path, src in hal.items():
        for m in re.finditer(r"\bpub\s+(?:unsafe\s+)?trait\s+(\w+)\b", src):
            found.setdefault(m.group(1), []).append((path, m))
    return found


def trait_items(hal, name, index=None):
    """The items of the HAL trait `name`, or None if the HAL does not define it."""
    found = (index or trait_index(hal)).get(name)
    if not found:
        return None
    if len(found) > 1:
        raise Refused(f"trait {name} is defined more than once in poulpy-hal")
    path, m = found[0]
    src = hal[path]
    start = src.index("{", m.end())
    body = src[start + 1 : closing(src, start)]
    if macros := top_level_macros(body):
        names = ", ".join(sorted({name for name, _ in macros}))
        raise Refused(f"trait {name} declares items through {names}!, which this check cannot read")
    return items(body)


def storage_items(hal):
    """The items that the `@storage` arm of `impl_backend_from!` implements."""
    src = hal[HAL / "layouts/mod.rs"]
    arm = src.index("(@storage", src.index("macro_rules! impl_backend_from"))
    start = src.index("{", src.index("=>", arm))
    body = src[start + 1 : closing(src, start)]
    if CONDITIONAL.search(body):
        raise Refused("conditional @storage items require a forwarding check for each configuration")
    return set(items(body))


def local_macros(capture):
    """For each macro of the capture backend, the positions of the arguments that name the functions it defines,
    and its expansion."""
    macros = {}
    for src in capture.values():
        for m in re.finditer(r"macro_rules!\s*(\w+)\s*\{", src):
            rules = src[m.end() : closing(src, m.end() - 1)]
            if CONDITIONAL.search(rules) or rules.count("=>") != 1:
                raise Refused(f"unsupported forwarding macro {m.group(1)}")
            pattern_start = rules.index("(")
            pattern_end = closing(rules, pattern_start, "(", ")")
            expansion_start = rules.index("{", pattern_end)
            expansion = rules[expansion_start + 1 : closing(rules, expansion_start)].replace("->", "  ")
            metavars = re.findall(r"\$(\w+)\s*:", rules[pattern_start:pattern_end])
            positions = [metavars.index(v) for v in re.findall(r"\bfn\s+\$(\w+)", expansion)]
            macros[m.group(1)] = (positions, expansion)
    return macros


def macro_items(body, macros):
    """The functions that the invocations of local macros at the top level of `body` define."""
    names = set()
    for name, start in top_level_macros(body):
        if name in macros:
            args = macro_arguments(body, start)
            names |= {args[i] for i in macros[name][0] if i < len(args)}
    return names


def capturing_impls(capture):
    """The traits implemented for `Capturing<B>`, each with the items its impl defines."""
    impls = {}
    header = re.compile(r"\bimpl\s*<")
    for path, src in capture.items():
        # Forwarding must be unconditional. Allow separate test modules and test imports.
        unconditional = re.sub(r"#\s*\[\s*cfg\(test\)\s*\]\s*(?:mod\s+tests\s*\{|use\s+[^;]+;)", "", src)
        if CONDITIONAL.search(unconditional):
            raise Refused(f"unsupported conditional forwarding in {path.name}")
        # An arrow would read as a closing angle bracket.
        src = src.replace("->", "  ")
        for m in header.finditer(src):
            generics_end = closing(src, m.end() - 1, "<", ">")
            body_start = src.index("{", generics_end)
            head = src[generics_end + 1 : body_start]
            target = re.fullmatch(r"\s*([\w:]+)\s*(?:<.*>)?\s+for\s+Capturing\s*<\s*\w+\s*>\s*(?:where[\s\S]*)?", head, re.S)
            if not target:
                if re.search(r"\bfor\s+(?:[\w:]+::)?Capturing\s*<", head):
                    raise Refused(f"unrecognized Capturing implementation: {head.strip()}")
                continue
            trait = target.group(1).split("::")[-1]
            body = src[body_start + 1 : closing(src, body_start)]
            if trait not in NON_HAL:
                impls.setdefault(trait, []).append((" ".join(head.split()), body))
    return impls


def check(hal, capture):
    """The errors of the blanked sources `hal` and `capture`, with the number of traits and forwards checked."""
    storage = storage_items(hal)
    index = trait_index(hal)
    impls = capturing_impls(capture)
    macros = local_macros(capture)
    errors, traits, forwards = [], 0, 0

    families = set(re.findall(r"\bpub\s+unsafe\s+trait\s+(\w+)", hal[EXTENSION_POINTS]))
    if not NOT_IMPLEMENTED <= families:
        raise Refused("cannot identify the HAL module family")
    expected = (families - NOT_IMPLEMENTED) | ADDITIONAL_TRAITS
    for trait in sorted(expected - impls.keys()):
        errors.append(f"{trait} is not implemented for Capturing<B>")
    for trait in sorted(impls.keys() - expected):
        errors.append(f"unexpected Capturing trait {trait}, resolve aliases or update the trait set")

    for trait, bodies in sorted(impls.items()):
        declared = trait_items(hal, trait, index)
        if declared is None:
            errors.append(f"cannot resolve HAL trait {trait}")
            continue
        traits += 1
        for head, body in bodies:
            defined = set(items(body)) | macro_items(body, macros)
            if re.search(r"impl_backend_from!\s*\(\s*@storage", body):
                defined |= storage
            for name, has_default in sorted(declared.items()):
                if has_default and name not in defined:
                    errors.append(f"{head} keeps the HAL default of {trait}::{name}: forward it to B")
            # The compiler refuses an item the trait does not declare, so one here is an item the parse lost.
            for name in sorted(defined - declared.keys()):
                errors.append(f"{head} defines {name}, which the parse of {trait} did not find")
            for name, params, fn_body in functions(body):
                errors += forward_errors(head, name, params, fn_body)
                forwards += 1
            errors += constant_errors(head, body)
    for name, (_, expansion) in sorted(macros.items()):
        for fn, params, fn_body in functions(expansion):
            errors += forward_errors(f"macro {name}!", fn, params, fn_body)
            forwards += 1
    return errors, traits, forwards


def sources(path, raw=None):
    """The blanked Rust sources under `path`, from `raw` where it holds a text."""
    raw = raw or {}
    return {p: blank(raw.get(p) or p.read_text()) for p in sorted(path.rglob("*.rs"))}


def item_span(src, name):
    """The span of the function `name` of `src`, from its `fn` to its closing brace."""
    m = re.search(rf"\n(\s*)fn {re.escape(name)}\b", src)
    if not m:
        raise Refused(f"self-test: no function {name}")
    start = m.start() + 1
    return start, closing(src, src.index("{", m.end())) + 1


def replace_item(src, name, text):
    start, end = item_span(src, name)
    return src[:start] + text + src[end:]


def edit_item(src, name, old, new):
    start, end = item_span(src, name)
    item = src[start:end]
    if not re.search(old, item):
        raise Refused(f"self-test: {name} has no {old}")
    return src[:start] + re.sub(old, new, item, count=1) + src[end:]


def wrap_trait_item(src, trait, name, first, after):
    """`src` with `first` opening the body of the function `name` of `trait`, and `after` following that function."""
    m = re.search(rf"\bpub\s+unsafe\s+trait\s+{trait}\b", src)
    if not m:
        raise Refused(f"self-test: no trait {trait}")
    start, end = (m.end() + offset for offset in item_span(src[m.end() :], name))
    body = src.index("{", start) + 1
    return src[:body] + first + src[body:end] + after + src[end:]


# `vec_znx_zero` forwarded through a local macro whose name argument follows an expression: a closure with commas,
# a turbofish with a trailing comma, character literals that read as a quote, a brace or a comma.
ZERO_MACRO = """
macro_rules! zero_forward {
    ($tag:expr, $name:ident) => {
        fn $name(module: &Module<Self>, res: &mut VecZnxBackendMut<'_, Self, Rg>, res_col: usize) {
            let _ = $tag;
            <B as HalVecZnxImpl<Rg>>::$name(module.reinterpret::<B>(), res, res_col)
        }
    };
}
"""


def mutants(hal, hal_raw, capture_raw):
    """Each mutant as its name, whether the check must refuse it, and the HAL and capture texts it changes."""
    forward = capture_raw[FORWARD]
    hal_impl = hal_raw[EXTENSION_POINTS]
    defaulted = sorted(n for n, d in trait_items(hal, "HalVecZnxImpl").items() if d)
    dropped = next(n for n in defaulted if re.search(rf"\n\s*fn {n}\b", forward))
    zero = lambda delimiters, tag: ZERO_MACRO + replace_item(
        forward, "vec_znx_zero", f"zero_forward!{delimiters[0]}{tag}, vec_znx_zero{delimiters[1]}"
    )
    return [
        # Two new defaulted items between two quote characters, which read as a string would hide.
        ("a quote character hides defaulted HAL items", True, {
            EXTENSION_POINTS: wrap_trait_item(
                hal_impl,
                "HalVecZnxImpl",
                dropped,
                "\n        let _ = '\"';",
                "\n    fn probe_b() {}\n    fn probe_c() -> char {\n        '\"'\n    }",
            )
        }, {}),
        ("a defaulted item left out", True, {}, {FORWARD: replace_item(forward, dropped, "")}),
        ("a forward that swaps two columns", True, {}, {
            FORWARD: edit_item(forward, "vec_znx_copy", r"res,\s*res_col,\s*a,\s*a_col", "res, a_col, a, res_col")
        }),
        ("a forward to another item", True, {}, {
            FORWARD: edit_item(forward, "vec_znx_zero", r"::vec_znx_zero\(", "::vec_znx_zero_derived(")
        }),
        ("a conditional forward", True, {}, {
            FORWARD: edit_item(forward, "vec_znx_zero", r"^", '#[cfg(feature = "x")]\n    ')
        }),
        ("a path to Capturing", True, {}, {
            FORWARD: forward.replace("for Capturing<B> {", "for super::Capturing<B> {", 1)
        }),
        ("character literals in a forward", False, {}, {
            FORWARD: edit_item(forward, "vec_znx_zero", r"\{", "{\n        let _ = ['{', '}', '\"', ',', '\\\\''];")
        }),
        ("a macro argument with commas, in parentheses", False, {}, {
            FORWARD: zero(("(", ");"), "|a, b| (a, b, ::std::convert::identity::<u8, >(0))")
        }),
        ("a macro argument with commas, in braces", False, {}, {FORWARD: zero(("{", "}"), "{ let _ = ','; '}' }")}),
        ("a macro argument with commas, in brackets", False, {}, {FORWARD: zero(("[", "];"), "move || ['{', ',']")}),
    ]


def self_test():
    hal_raw = {p: p.read_text() for p in sorted(HAL.rglob("*.rs"))}
    capture_raw = {p: p.read_text() for p in sorted(CAPTURE.rglob("*.rs"))}
    hal, capture = sources(HAL), sources(CAPTURE)
    failures = []
    for name, faulty, hal_changes, capture_changes in mutants(hal, hal_raw, capture_raw):
        try:
            errors = check(
                {**hal, **{p: blank(t) for p, t in hal_changes.items()}},
                {**capture, **{p: blank(t) for p, t in capture_changes.items()}},
            )[0]
        except Refused as refused:
            errors = [str(refused)]
        if faulty and not errors:
            failures.append(f"accepts {name}")
        elif not faulty and errors:
            failures.append(f"refuses {name}: {errors[0]}")
    for failure in failures:
        print(f"error: the check {failure}", file=sys.stderr)
    if failures:
        sys.exit(1)
    print("The forwarding check refuses each faulty mutant and accepts each valid one.")


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    if sys.argv[1:]:
        sys.exit(__doc__)
    try:
        errors, traits, forwards = check(sources(HAL), sources(CAPTURE))
    except Refused as refused:
        sys.exit(str(refused))
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if errors:
        sys.exit(1)
    print(f"Capturing<B> forwards every defaulted item of its {traits} HAL traits, and {forwards} forwards pass their parameters in order.")


if __name__ == "__main__":
    main()
