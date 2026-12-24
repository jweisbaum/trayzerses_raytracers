//! Small, deliberately restricted Rust to WGSL translator for the HF kernel.
//! The same function tokens feed CubeCL. No runtime shader assembly or
//! separately maintained copy of the physics is required.
#![forbid(unsafe_code)]
use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::{quote, ToTokens};
use std::collections::HashMap;
use syn::{
    parse_macro_input, BinOp, Block, Error, Expr, FnArg, GenericArgument, Item, ItemFn, Lit, Pat,
    PathArguments, Result, ReturnType, Stmt, Type, UnOp,
};

/// Expand a sequence of scalar functions ending in `kernel` to a WGSL
/// string literal. The three storage arguments are implicit in helper calls.
#[proc_macro]
pub fn shader(input: TokenStream) -> TokenStream {
    let file = parse_macro_input!(input as syn::File);
    match generate(&file) {
        Ok(source) => quote!(#source),
        Err(err) => err.into_compile_error(),
    }
    .into()
}

const STORAGE: [&str; 3] = ["scene", "inputs", "output"];
const HEADER: &str = "@group(0) @binding(0) var<storage, read> scene: array<f32>;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
";
fn unsupported<T>(node: impl ToTokens, why: &str) -> Result<T> {
    Err(Error::new_spanned(
        node,
        format!("unsupported HF shader syntax: {why}"),
    ))
}

fn scalar(ty: &Type) -> Result<&'static str> {
    match ty {
        Type::Group(g) => scalar(&g.elem),
        Type::Paren(p) => scalar(&p.elem),
        Type::Path(p) if p.qself.is_none() && p.path.is_ident("f32") => Ok("f32"),
        Type::Path(p) if p.qself.is_none() && p.path.is_ident("i32") => Ok("i32"),
        Type::Path(p) if p.qself.is_none() && p.path.is_ident("bool") => Ok("bool"),
        Type::Path(p)
            if p.qself.is_none() && (p.path.is_ident("u32") || p.path.is_ident("usize")) =>
        {
            Ok("u32")
        }
        _ => unsupported(ty, "expected f32, u32, usize, i32 or bool"),
    }
}

fn variable(pat: &Pat) -> Result<(String, bool)> {
    if let Pat::Ident(p) = pat {
        if p.by_ref.is_none() && p.subpat.is_none() {
            return Ok((p.ident.to_string(), p.mutability.is_some()));
        }
    }
    unsupported(pat, "expected a simple identifier")
}

fn array_type(ty: &Type, name: &str) -> Result<()> {
    if let Type::Reference(r) = ty {
        if r.mutability.is_some() && name != "output" {
            return unsupported(ty, "only output may be writable");
        }
        if matches!(&*r.elem,Type::Slice(s) if scalar(&s.elem).ok()==Some("f32")) {
            return Ok(());
        }
        if let Type::Path(p) = &*r.elem {
            if let Some(seg) = p.path.segments.last() {
                if let PathArguments::AngleBracketed(g) = &seg.arguments {
                    if seg.ident == "Array"
                        && g.args.len() == 1
                        && matches!(g.args.first(),Some(GenericArgument::Type(t)) if scalar(t).ok()==Some("f32"))
                    {
                        return Ok(());
                    }
                }
            }
        }
    }
    unsupported(
        ty,
        "expected a storage binding of type &[f32] or &mut [f32]",
    )
}

struct Function<'a> {
    item: &'a ItemFn,
    // None marks a global storage buffer. Keep its name and position
    // to reject a caller silently swapping two equal-typed buffers.
    params: Vec<(String, Option<&'static str>)>,
    ret: Option<&'static str>,
}
type Functions<'a> = HashMap<String, Function<'a>>;

fn signature(f: &ItemFn) -> Result<Function<'_>> {
    let sig = &f.sig;
    if sig.asyncness.is_some()
        || sig.unsafety.is_some()
        || sig.abi.is_some()
        || sig.constness.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
    {
        return unsupported(sig, "expected an ordinary non-generic function");
    }
    let mut params = Vec::new();
    for param in &sig.inputs {
        let FnArg::Typed(arg) = param else {
            return unsupported(param, "method receiver");
        };
        let (name, mutable) = variable(&arg.pat)?;
        if mutable {
            return unsupported(param, "mutable parameter, use a local copy");
        }
        let ty = if STORAGE.contains(&name.as_str()) {
            array_type(&arg.ty, &name)?;
            if sig.ident == "kernel"
                && name == "output"
                && !matches!(&*arg.ty,Type::Reference(r) if r.mutability.is_some())
            {
                return unsupported(param, "kernel output must be &mut [f32]");
            }
            None
        } else {
            Some(scalar(&arg.ty)?)
        };
        params.push((name, ty));
    }
    let ret = match &sig.output {
        ReturnType::Default => None,
        ReturnType::Type(_, t) if matches!(&**t,Type::Tuple(tuple) if tuple.elems.is_empty()) => {
            None
        }
        ReturnType::Type(_, t) => Some(scalar(t)?),
    };
    if sig.ident == "kernel" && (ret.is_some() || !params.iter().map(|p| p.0.as_str()).eq(STORAGE))
    {
        return unsupported(
            sig,
            "expected fn kernel(scene, inputs, output) with three storage buffers",
        );
    }
    Ok(Function {
        item: f,
        params,
        ret,
    })
}

fn generate(file: &syn::File) -> Result<String> {
    let mut functions = Functions::new();
    let mut order = Vec::new();
    for item in &file.items {
        let Item::Fn(f) = item else {
            return unsupported(item, "only bare functions are accepted");
        };
        let name = f.sig.ident.to_string();
        if functions.insert(name.clone(), signature(f)?).is_some() {
            return unsupported(&f.sig.ident, "duplicate function");
        }
        order.push(name);
    }
    if !matches!(order.last(),Some(name) if name=="kernel") {
        return Err(Error::new(
            Span::call_site(),
            "the final HF shader function must be kernel",
        ));
    }
    let mut out = HEADER.to_owned();
    for name in order {
        let f = &functions[&name];
        let entry = name == "kernel";
        if entry {
            out.push_str("@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) ");
        } else {
            let args = f
                .params
                .iter()
                .filter_map(|(n, t)| t.map(|ty| format!("v_{n}: {ty}")))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!("fn h_{name}({args}) "));
            if let Some(ty) = f.ret {
                out.push_str(&format!("-> {ty} "))
            }
        }
        let emitter = Emitter {
            functions: &functions,
            entry,
        };
        emitter.block(&mut out, &f.item.block, f.ret.is_some())?;
    }
    Ok(out)
}

fn bare(e: &Expr) -> &Expr {
    match e {
        Expr::Group(g) => bare(&g.expr),
        Expr::Paren(p) => bare(&p.expr),
        _ => e,
    }
}
fn ident(e: &Expr) -> Result<String> {
    if let Expr::Path(p) = bare(e) {
        if let Some(id) = p.path.get_ident() {
            return Ok(id.to_string());
        }
    }
    unsupported(e, "expected a single identifier")
}
fn literal(lit: &Lit) -> Result<String> {
    match lit {
        Lit::Bool(v) => Ok(v.value.to_string()),
        Lit::Int(v) => {
            let suffix = match v.suffix() {
                "" => "",
                "u32" | "usize" => "u",
                "i32" => "i",
                "f32" => ".0f",
                _ => return unsupported(v, "integer suffix"),
            };
            Ok(format!("{}{suffix}", v.base10_digits()))
        }
        Lit::Float(v) => {
            let mut n = v.base10_digits().to_owned();
            if n.ends_with('.') {
                n.push('0')
            }
            match v.suffix() {
                "" => (),
                "f32" => n.push('f'),
                _ => return unsupported(v, "float suffix"),
            }
            Ok(n)
        }
        _ => unsupported(lit, "non-numeric literal"),
    }
}
fn assigning(op: &BinOp) -> bool {
    matches!(
        op,
        BinOp::AddAssign(_)
            | BinOp::SubAssign(_)
            | BinOp::MulAssign(_)
            | BinOp::DivAssign(_)
            | BinOp::RemAssign(_)
            | BinOp::BitXorAssign(_)
            | BinOp::BitAndAssign(_)
            | BinOp::BitOrAssign(_)
            | BinOp::ShlAssign(_)
            | BinOp::ShrAssign(_)
    )
}

struct Emitter<'a> {
    functions: &'a Functions<'a>,
    entry: bool,
}

impl Emitter<'_> {
    fn block(&self, out: &mut String, body: &Block, tail: bool) -> Result<()> {
        out.push_str("{\n");
        for (i, stmt) in body.stmts.iter().enumerate() {
            match stmt {
                Stmt::Local(local) => {
                    let (pat, ty) = match &local.pat {
                        Pat::Type(p) => (&*p.pat, format!(": {}", scalar(&p.ty)?)),
                        p => (p, String::new()),
                    };
                    let (name, mutable) = variable(pat)?;
                    if STORAGE.contains(&name.as_str())
                        || matches!(name.as_str(), "ABSOLUTE_POS" | "ABSOLUTE_POS_X")
                    {
                        return unsupported(pat, "shadowing a global binding");
                    }
                    let Some(init) = &local.init else {
                        return unsupported(local, "uninitialized variable");
                    };
                    if init.diverge.is_some() {
                        return unsupported(local, "let-else");
                    }
                    let kind = if mutable { "var" } else { "let" };
                    let value = self.expr(&init.expr)?;
                    out.push_str(&format!("{kind} v_{name}{ty} = {value};\n"));
                }
                Stmt::Expr(e, semi) => self.statement(
                    out,
                    bare(e),
                    tail && semi.is_none() && i + 1 == body.stmts.len(),
                )?,
                _ => return unsupported(stmt, "nested item or macro"),
            }
        }
        out.push_str("}\n");
        Ok(())
    }

    fn statement(&self, out: &mut String, e: &Expr, tail: bool) -> Result<()> {
        match e {
            Expr::If(cond) if !tail => {
                out.push_str(&format!("if ({}) ", self.expr(&cond.cond)?));
                self.block(out, &cond.then_branch, false)?;
                if let Some((_, other)) = &cond.else_branch {
                    out.push_str("else ");
                    match &**other {
                        Expr::If(_) => self.statement(out, other, false)?,
                        Expr::Block(b) if b.label.is_none() => self.block(out, &b.block, false)?,
                        _ => return unsupported(other, "else body"),
                    }
                }
            }
            Expr::While(w) if w.label.is_none() && !tail => {
                out.push_str(&format!("while ({}) ", self.expr(&w.cond)?));
                self.block(out, &w.body, false)?;
            }
            Expr::Break(b) if b.label.is_none() && b.expr.is_none() => out.push_str("break;\n"),
            Expr::Continue(c) if c.label.is_none() => out.push_str("continue;\n"),
            Expr::Return(r) => {
                if let Some(v) = &r.expr {
                    out.push_str(&format!("return {};\n", self.expr(v)?))
                } else {
                    out.push_str("return;\n")
                }
            }
            Expr::Assign(a) if !tail => out.push_str(&format!(
                "{} = {};\n",
                self.expr(&a.left)?,
                self.expr(&a.right)?
            )),
            Expr::Binary(b) if assigning(&b.op) && !tail => out.push_str(&format!(
                "{} {} {};\n",
                self.expr(&b.left)?,
                b.op.to_token_stream(),
                self.expr(&b.right)?
            )),
            _ if tail => out.push_str(&format!("return {};\n", self.expr(e)?)),
            Expr::Call(_) => out.push_str(&format!("{};\n", self.expr(e)?)),
            _ => return unsupported(e, "statement"),
        }
        Ok(())
    }

    fn expr(&self, e: &Expr) -> Result<String> {
        match bare(e) {
            Expr::Path(_) => {
                let name = ident(e)?;
                if matches!(name.as_str(), "ABSOLUTE_POS" | "ABSOLUTE_POS_X") {
                    if !self.entry {
                        return unsupported(e, "pass the invocation index into helpers explicitly");
                    }
                    Ok("id.x".into())
                } else if STORAGE.contains(&name.as_str()) {
                    Ok(name)
                } else {
                    Ok(format!("v_{name}"))
                }
            }
            Expr::Lit(x) => literal(&x.lit),
            Expr::Cast(c) => Ok(format!("{}({})", scalar(&c.ty)?, self.expr(&c.expr)?)),
            Expr::Unary(u) if matches!(u.op, UnOp::Neg(_) | UnOp::Not(_)) => Ok(format!(
                "({}{})",
                u.op.to_token_stream(),
                self.expr(&u.expr)?
            )),
            Expr::Binary(b) if !assigning(&b.op) => Ok(format!(
                "({} {} {})",
                self.expr(&b.left)?,
                b.op.to_token_stream(),
                self.expr(&b.right)?
            )),
            Expr::Index(index) => {
                let name = ident(&index.expr)?;
                if !STORAGE.contains(&name.as_str()) {
                    return unsupported(e, "only storage arrays can be indexed");
                }
                Ok(format!("{name}[{}]", self.expr(&index.index)?))
            }
            Expr::Call(call) => {
                let name = ident(&call.func)?;
                let Some(f) = self.functions.get(&name) else {
                    return unsupported(&call.func, "unknown helper");
                };
                if name == "kernel" || call.args.len() != f.params.len() {
                    return unsupported(e, "invalid helper call");
                }
                let mut args = Vec::new();
                for (arg, (param, ty)) in call.args.iter().zip(&f.params) {
                    if ty.is_some() {
                        args.push(self.expr(arg)?)
                    } else if ident(arg)? != *param {
                        return unsupported(
                            arg,
                            "global storage buffer does not match helper binding",
                        );
                    }
                }
                Ok(format!("h_{name}({})", args.join(", ")))
            }
            Expr::MethodCall(call) if call.turbofish.is_none() => {
                let method = call.method.to_string();
                let (func, arity) = match method.as_str() {
                    "len" if call.args.is_empty() => {
                        let name = ident(&call.receiver)?;
                        if !STORAGE.contains(&name.as_str()) {
                            return unsupported(e, "len requires a storage array");
                        }
                        return Ok(format!("arrayLength(&{name})"));
                    }
                    "abs" | "exp" | "sqrt" | "floor" | "sin" | "cos" | "asin" | "acos" | "tan"
                    | "ceil" => (method.as_str(), 0),
                    "ln" => ("log", 0),
                    "min" | "max" | "atan2" => (method.as_str(), 1),
                    "powf" => ("pow", 1),
                    _ => return unsupported(e, "method"),
                };
                if call.args.len() != arity {
                    return unsupported(e, "method argument count");
                }
                let mut args = vec![self.expr(&call.receiver)?];
                for arg in &call.args {
                    args.push(self.expr(arg)?)
                }
                Ok(format!("{func}({})", args.join(", ")))
            }
            _ => unsupported(e, "expression"),
        }
    }
}

/// Use one call-site hygiene context for the CubeCL attributes and their
/// input, including identifiers referenced by CubeCL's generated IR builder.
#[proc_macro]
pub fn cube_kernels(input: TokenStream) -> TokenStream {
    let source = parse_macro_input!(input as syn::File);
    let mut items = quote! {};
    for item in source.items {
        let Item::Fn(f) = item else {
            return Error::new_spanned(item, "expected Rust kernel function")
                .into_compile_error()
                .into();
        };
        let attr = if f.sig.ident == "kernel" {
            quote!(#[cube(launch)])
        } else {
            quote!(#[cube])
        };
        items.extend(quote!(#[allow(unused_assignments,clippy::all)] #attr #f));
    }
    items.to_string().parse().expect("tokenized Rust kernel")
}

#[cfg(test)]
mod tests {
    use super::*;
    use syn::parse_quote;

    #[test]
    fn slices_implicit_globals_arithmetic_and_control_flow() {
        let src = generate(&parse_quote! {
            fn sum(scene:&[f32], n:usize)->f32 {
                let mut i:usize=0usize;
                let mut s=0.0f32;
                while i<n {
                    if i>=scene.len(){break;}
                    s+=scene[i].abs().sqrt();
                    i+=1usize;
                }
                s.max(0.01).ln()
            }
            fn kernel(scene:&[f32],inputs:&[f32],output:&mut [f32]){
                let i=ABSOLUTE_POS;
                if i>=inputs.len(){return;}
                output[i]=sum(scene,inputs[i] as usize);
            }
        })
        .unwrap();
        for fragment in [
            "fn h_sum(v_n: u32) -> f32",
            "var v_i: u32 = 0u;",
            "v_s += sqrt(abs(scene[v_i]));",
            "return log(max(v_s, 0.01));",
            "let v_i = id.x;",
            "arrayLength(&inputs)",
            "output[v_i] = h_sum(u32(inputs[v_i]));",
        ] {
            assert!(src.contains(fragment), "missing {fragment} in {src}");
        }
    }

    #[test]
    fn supports_array_bindings_and_axis_builtin() {
        let src = generate(&parse_quote! {
            fn kernel(scene:&Array<f32>,inputs:&Array<f32>,output:&mut Array<f32>){
                let k=ABSOLUTE_POS_X;
                output[k]=inputs[k]*scene[0u32];
            }
        })
        .unwrap();
        assert!(src.contains("let v_k = id.x;"));
    }

    #[test]
    fn rejects_hidden_buffer_swaps_and_unknown_methods() {
        assert!(generate(&parse_quote! {
            fn get(scene:&[f32])->f32{scene[0]}
            fn kernel(scene:&[f32],inputs:&[f32],output:&mut [f32]){output[0]=get(inputs);}
        })
        .is_err());
        assert!(generate(&parse_quote! {
            fn kernel(scene:&[f32],inputs:&[f32],output:&mut [f32]){output[0]=inputs[0].unknown();}
        })
        .is_err());
    }
}
