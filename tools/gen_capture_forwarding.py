"""Generates poulpy-hal/src/capture/forward.rs from poulpy-hal/src/oep/hal_impl.rs.

Every method of the HAL extension points is forwarded by `Capturing<B>` to its base backend `B`, the operands
retagged in place. The methods named in TAPPED go through `capture::tapped` for reporting and its associated
scratch sizing. A method with a default body that the generator cannot forward keeps that
default, which composes the forwarded methods.

Usage: python3 tools/gen_capture_forwarding.py [--check]
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = ROOT / "poulpy-hal/src/oep/hal_impl.rs"
TARGET = ROOT / "poulpy-hal/src/capture/forward.rs"

SKIPPED_TRAITS = {"HalModuleImpl"}

# Reporting methods and their associated scratch queries, by trait.
TAPPED = {
    "HalVecZnxImpl": {"vec_znx_switch_ring", "vec_znx_normalize", "vec_znx_normalize_assign", "vec_znx_lsh_assign",
                      "vec_znx_lsh_tmp_bytes",
                      "vec_znx_gadget_decompose",},
    "HalVecZnxCIImpl": {"vec_znx_ci_embed", "vec_znx_ci_trace"},
    "HalVecZnxBigImpl": {"vec_znx_big_normalize"},
    "HalVecZnxDftImpl": {"vec_znx_idft_normalize"},
}

# Compose through the reporting normalization before a shifted column is added or subtracted.
COMPOSED = {f"vec_znx_{direction}{suffix}" for direction in ("lsh", "rsh")
            for suffix in ("", "_assign", "_add", "_sub", "_tmp_bytes")}
COMPOSED.difference_update({"vec_znx_lsh_assign", "vec_znx_lsh_tmp_bytes"})
COMPOSED.update({"mat_znx_normalize", "mat_znx_normalize_assign", "mat_znx_normalize_tmp_bytes"})

# Views whose type names the backend, and the function of `capture::retag` that rebuilds each for the base.
RETAG = {
    "VecZnxBigBackendRef": "big_ref",
    "VecZnxBigBackendMut": "big_mut",
    "VecZnxDftBackendRef": "dft_ref",
    "VecZnxDftBackendMut": "dft_mut",
    "SvpPPolBackendRef": "svp_ref",
    "SvpPPolBackendMut": "svp_mut",
    "VmpPMatBackendRef": "vmp_ref",
    "VmpPMatBackendMut": "vmp_mut",
    "CnvPVecLBackendRef": "cnv_left_ref",
    "CnvPVecLBackendMut": "cnv_left_mut",
    "CnvPVecRBackendRef": "cnv_right_ref",
    "CnvPVecRBackendMut": "cnv_right_mut",
}


def matching(src, start, open_char, close_char):
    """Index past the bracket that closes the one opened just before `start`."""
    depth, i = 1, start
    while depth:
        depth += {open_char: 1, close_char: -1}.get(src[i], 0)
        i += 1
    return i


def split_top(text):
    parts, depth, cur = [], 0, ""
    for i, c in enumerate(text):
        if c in "<([":
            depth += 1
        elif c in ")]" or (c == ">" and text[i - 1] != "-"):
            depth -= 1
        if c == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += c
    if cur.strip():
        parts.append(cur.strip())
    return parts


def parse_traits(src):
    src = re.sub(r"//[^\n]*", "", src)
    traits = []
    for m in re.finditer(r"pub unsafe trait (\w+)(<[^>]*>)?\s*:\s*([^{]*)\{", src):
        name, generics = m.group(1), m.group(2) or ""
        end = matching(src, m.end(), "{", "}")
        body, items, i = src[m.end() : end - 1], [], 0
        while i < len(body):
            item = re.compile(r"\s*(?:#\[[^\]]*\]\s*)*(type\s+(\w+)[^;]*;|fn\s+(\w+))").match(body, i)
            if not item:
                i += 1
                continue
            if item.group(2):
                items.append(("type", item.group(2), None, None))
                i = item.end()
                continue
            # The signature ends at the `;` of a required method or the `{` of a default body.
            j, depth = item.end(), 0
            while True:
                c = body[j]
                if c in "(<[":
                    depth += 1
                elif c in ")]" or (c == ">" and body[j - 1] != "-"):
                    depth -= 1
                elif c in ";{" and depth == 0:
                    break
                j += 1
            signature = " ".join(body[item.start(1) : j].split())
            default = body[j] == "{"
            items.append(("fn", item.group(3), signature, default))
            i = matching(body, j + 1, "{", "}") if default else j + 1
        traits.append((name, generics, items))
    return traits


def impl_header(name, generics):
    """`unsafe impl<...> Trait<..> for Capturing<B>` for the trait `name` of generics `generics`."""
    params = [p.split("=")[0].strip() for p in split_top(generics[1:-1])] if generics else []
    names = [p.split(":")[0].strip() for p in params]
    args = f"<{', '.join(names)}>" if names else ""
    bounds = ", ".join([f"B: {name}{args} + 'static"] + params)
    return f"unsafe impl<{bounds}> {name}{args} for Capturing<B>", f"<B as {name}{args}>"


def forward(trait, base, name, signature):
    """The forwarding of one method, or None when one of its parameters cannot be retagged."""
    m = re.match(r"fn (\w+)(<.*?>)?\s*\((.*)\)\s*(?:->\s*(.*?))?\s*(where .*)?$", signature)
    if m.group(2) or m.group(5):
        return None
    params = [tuple(x.strip() for x in p.split(":", 1)) for p in split_top(m.group(3))]
    plist = ", ".join(f"{n}: {t}" for n, t in params)
    head = f"    fn {name}({plist}){' -> ' + m.group(4) if m.group(4) else ''} {{\n"
    if name in TAPPED.get(trait, ()):
        args = ", ".join(n for n, _ in params)
        types = "B, Rg" if "<Rg>" in base else "B"
        return head + f"        tapped::{name}::<{types}>({args})\n    }}\n"
    args = []
    for n, t in params:
        view = next((v for v in RETAG if re.search(r"\b" + v + r"\b", t)), None)
        if t.startswith("&Module<Self>"):
            args.append(f"{n}.reinterpret::<B>()")
        elif "ScratchArena" in t:
            args.append(f"&mut {n}.borrow().into_backend::<B>()")
        elif view and t.startswith("&mut "):
            args.append(f"&mut retag::{RETAG[view]}({n})")
        elif view and t.startswith("&"):
            args.append(f"&retag::{RETAG[view]}({n})")
        elif "CnvDftAccTerm" in t:
            args.append(f"retag::cnv_terms({n})")
        elif view or "Self, " in t.replace("'_, Self, ", "") or re.search(r"\[.*Self", t):
            return None
        else:
            args.append(n)
    call = f"{base}::{name}({', '.join(args)})"
    if name in {"vec_znx_add_noise", "vec_znx_fill_uniform_source", "scalar_znx_fill_distribution"}:
        extra = {"vec_znx_add_noise": "base2k, k, noise, seed",
                 "vec_znx_fill_uniform_source": "base2k, k",
                 "scalar_znx_fill_distribution": "dist"}[name]
        return (head + f"        {call};\n"
                f"        tapped::{name}::<B, Rg>(module.reinterpret(), res, res_col, {extra});\n    }}\n")
    if name == "vec_znx_big_add_noise":
        return (head + f"        {call};\n"
                "        super::report::<B, Rg, _>(|tap| tap.sampled(module.reinterpret::<B>(), "
                "(res.n(), res.size()), base2k, k, noise, seed));\n    }\n")
    return head + f"        {call}\n    }}\n"


def generate():
    out = [
        "// Generated by tools/gen_capture_forwarding.py. Do not edit: run the tool.",
        "",
        "use super::{Capturing, retag, tapped};",
        "use crate::layouts::{",
        "    ConjugateInvariant, MatZnxBackendMut, MatZnxBackendRef, Module, Ring, ScalarZnxBackendMut, ScalarZnxBackendRef,",
        "    ScratchArena, VecZnxBackendMut, VecZnxBackendRef, VecZnxBigBackendMut,",
        "};",
        "use crate::oep::*;",
        "use crate::prng::PRNG;",
        "use crate::sampling::{Distribution, Noise};",
        "use crate::source::{PrivateSeed, Source};",
        "",
    ]
    kept = []
    for trait, generics, items in parse_traits(SOURCE.read_text()):
        if trait in SKIPPED_TRAITS:
            continue
        header, base = impl_header(trait, generics)
        out.append(f"{header} {{")
        for kind, name, signature, default in items:
            if kind == "type":
                out.append(f"    type {name} = {base}::{name};")
                continue
            body = None if name in COMPOSED else forward(trait, base, name, signature)
            if body is None:
                if not default:
                    raise SystemExit(f"{trait}::{name}: a required method with a parameter the generator cannot retag")
                kept.append(f"{trait}::{name}")
                continue
            out.append(body.rstrip("\n"))
        out.append("}")
        out.append("")
    return "\n".join(out), kept


def main():
    text, kept = generate()
    if "--check" in sys.argv:
        import subprocess

        formatted = subprocess.run(
            ["rustfmt", "--edition", "2024", "--emit", "stdout", "--config-path", str(ROOT)],
            input=text,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        if formatted != TARGET.read_text():
            raise SystemExit(f"{TARGET.relative_to(ROOT)} is stale: run tools/gen_capture_forwarding.py")
        return
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_text(text)
    print(f"wrote {TARGET.relative_to(ROOT)}; default bodies kept: {', '.join(kept) or 'none'}")


main()
