//! Language-owned scalar semantics as total, typed-bit recipes.
//!
//! The terminal vocabulary contains only unsigned word arithmetic, comparisons,
//! Boolean selection and bit-preserving transport. Both interpretation and kernel
//! construction consume this same graph. `exp` and `log` preserve the ordered
//! Sun/FreeBSD f32 recipes; their scalar steps expand through the same owner.
//! `sqrt` is correctly rounded, and `sin`/`cos` evaluate the FreeBSD kernels in
//! 64-bit fixed point with one final rounding. Every math recipe returns the
//! canonical NaN for a NaN operand. `exp`, `log`, `sin` and `cos` are within one
//! ulp; `sqrt` is exact.
//!
//! The exp/log recipes and the sin/cos kernel coefficients originate in FreeBSD msun:
//! Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//! Developed at SunPro, a Sun Microsystems, Inc. business. Permission to use,
//! copy, modify, and distribute this software is freely granted, provided
//! that this notice is preserved.

pub mod conversion;
mod primitive;

pub use crate::expr::CmpOp;
use crate::intrinsics::MathOp;
use crate::syntax::ast;
use crate::types::DType;
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

pub const VERSION: &str = "seismic-scalar-reference-bits-v5";

/// Operation identities describe source semantics, never physical approximations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ScalarOp {
    Binary(ast::BinaryOp),
    Unary(ast::UnaryOp),
    Math(MathOp),
    Cast(DType),
    /// Exact payload transport between F32 and U32.
    Bitcast(DType),
    /// A signed 64-bit two's-complement integer, given as the U32 words
    /// `(low, high)`, rounded once to nearest-even in the float dtype. It equals
    /// `integer_to_float` for every value in `[-2^63, 2^63)`.
    IntegerToFloat(DType),
}

/// The scalar meaning of an ordinary checked primitive. Structural primitives
/// have no scalar recipe; their owning source constructor handles them.
pub fn scalar_operation(primitive: &crate::intrinsics::PrimitiveId) -> Option<ScalarOp> {
    use crate::intrinsics::PrimitiveId;
    Some(match primitive {
        PrimitiveId::Unary(op) => ScalarOp::Unary(*op),
        PrimitiveId::Binary(op) => ScalarOp::Binary(*op),
        PrimitiveId::Math(op) => ScalarOp::Math(*op),
        PrimitiveId::Cast(dtype) => ScalarOp::Cast(*dtype),
        PrimitiveId::Bitcast(dtype) => ScalarOp::Bitcast(*dtype),
        _ => return None,
    })
}

/// Payload bits are authoritative, including NaN payloads and signed zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ReferenceScalar {
    F16(u16),
    BF16(u16),
    F32(u32),
    I32(i32),
    U32(u32),
    U64(u64),
    Bool(bool),
}
impl ReferenceScalar {
    pub fn dtype(self) -> DType {
        match self {
            Self::F16(_) => DType::F16,
            Self::BF16(_) => DType::BF16,
            Self::F32(_) => DType::F32,
            Self::I32(_) => DType::I32,
            Self::U32(_) => DType::U32,
            Self::U64(_) => DType::U64,
            Self::Bool(_) => DType::Bool,
        }
    }
    /// The payload, zero-extended. Only a U64 payload exceeds 32 bits.
    pub fn bits(self) -> u64 {
        match self {
            Self::F16(x) | Self::BF16(x) => u64::from(x),
            Self::F32(x) | Self::U32(x) => u64::from(x),
            Self::I32(x) => u64::from(x as u32),
            Self::U64(x) => x,
            Self::Bool(x) => u64::from(x),
        }
    }
    /// The payload of a dtype; bits above its width are discarded.
    pub fn from_bits(dtype: DType, bits: u64) -> Self {
        match dtype {
            DType::F16 => Self::F16(bits as u16),
            DType::BF16 => Self::BF16(bits as u16),
            DType::F32 => Self::F32(bits as u32),
            DType::I32 => Self::I32(bits as i32),
            DType::U32 => Self::U32(bits as u32),
            DType::U64 => Self::U64(bits),
            DType::Bool => Self::Bool(bits != 0),
        }
    }
    /// Diagnostic projection only. Semantic operations consume `bits` instead.
    pub fn to_f64(self) -> f64 {
        match self {
            Self::F16(x) => conversion::exact_f64(DType::F16, u32::from(x)),
            Self::BF16(x) => conversion::exact_f64(DType::BF16, u32::from(x)),
            Self::F32(x) => f32::from_bits(x) as f64,
            Self::I32(x) => f64::from(x),
            Self::U32(x) => f64::from(x),
            Self::U64(x) => x as f64,
            Self::Bool(x) => f64::from(u8::from(x)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReferenceValue {
    ordinal: u32,
    ty: DType,
}
impl ReferenceValue {
    pub fn ordinal(self) -> usize {
        self.ordinal as usize
    }
    pub fn ty(self) -> DType {
        self.ty
    }
}
type V = ReferenceValue;

// These are recipe-construction operations. They do not survive as terminals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum BitOp {
    And,
    Shl,
    Shr,
}

/// Word operations act on two words of one width, U32 or U64. A shift count
/// is a word of the shifted width and is below that width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WordOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Shl,
    Shr,
}

/// There is deliberately no floating terminal, division terminal or source-op
/// callback: expanding a recipe cannot recursively request another scalar recipe.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ReferenceNode {
    Input { operand: u32, dtype: DType },
    Constant(ReferenceScalar),
    Word { op: WordOp, a: V, b: V },
    Compare { op: CmpOp, a: V, b: V },
    And { a: V, b: V },
    Not { value: V },
    Select { condition: V, yes: V, no: V },
    /// The payload word of a value: U64 for a U64 value, else U32.
    Bits { value: V },
    FromBits { value: V, dtype: DType },
    /// A word of the other width: zero extension from U32 to U64, or the low
    /// word of a U64.
    Resize { value: V, dtype: DType },
}
impl ReferenceNode {
    fn operands(&self) -> Vec<V> {
        match *self {
            Self::Input { .. } | Self::Constant(_) => vec![],
            Self::Word { a, b, .. } | Self::Compare { a, b, .. } | Self::And { a, b } => {
                vec![a, b]
            }
            Self::Not { value }
            | Self::Bits { value }
            | Self::FromBits { value, .. }
            | Self::Resize { value, .. } => vec![value],
            Self::Select { condition, yes, no } => vec![condition, yes, no],
        }
    }
    fn ty(&self) -> DType {
        match *self {
            Self::Input { dtype, .. }
            | Self::FromBits { dtype, .. }
            | Self::Resize { dtype, .. } => dtype,
            Self::Constant(value) => value.dtype(),
            Self::Word { a, .. } => a.ty,
            Self::Bits { value } => word_type(value.ty),
            Self::Compare { .. } | Self::And { .. } | Self::Not { .. } => DType::Bool,
            Self::Select { yes, .. } => yes.ty,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalarFailure {
    IntegerDivisionByZero,
    SignedDivisionOverflow,
    ShiftCount,
}
impl ScalarFailure {
    pub fn message(self) -> &'static str {
        match self {
            Self::IntegerDivisionByZero => "integer division by zero",
            Self::SignedDivisionOverflow => "signed integer division overflow",
            Self::ShiftCount => "integer shift count must be below the operand width",
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceRecipe {
    nodes: Box<[ReferenceNode]>,
    output: V,
    failures: Box<[(V, ScalarFailure)]>,
}
impl ReferenceRecipe {
    pub fn nodes(&self) -> &[ReferenceNode] {
        &self.nodes
    }
    pub fn output(&self) -> V {
        self.output
    }
    /// Failure predicates are evaluated at the owning source operation, after
    /// total eager evaluation of its bit recipe and before publishing its result.
    pub fn failures(&self) -> &[(V, ScalarFailure)] {
        &self.failures
    }
    /// The recipe of a use whose failures are proved unreachable: the same output
    /// and operands, without the failure predicates and the nodes only they read.
    pub fn without_failures(&self) -> Self {
        let mut live = vec![false; self.nodes.len()];
        live[self.output.ordinal()] = true;
        for (ordinal, node) in self.nodes.iter().enumerate().rev() {
            if matches!(node, ReferenceNode::Input { .. }) {
                live[ordinal] = true;
            }
            if live[ordinal] {
                for operand in node.operands() {
                    live[operand.ordinal()] = true;
                }
            }
        }
        let mut renumbered: Vec<Option<V>> = vec![None; self.nodes.len()];
        let mut nodes = Vec::new();
        for (ordinal, node) in self.nodes.iter().enumerate() {
            if !live[ordinal] {
                continue;
            }
            let at = |v: V| renumbered[v.ordinal()].expect("operand precedes its use");
            let node = match *node {
                ReferenceNode::Input { .. } | ReferenceNode::Constant(_) => node.clone(),
                ReferenceNode::Word { op, a, b } => ReferenceNode::Word {
                    op,
                    a: at(a),
                    b: at(b),
                },
                ReferenceNode::Compare { op, a, b } => ReferenceNode::Compare {
                    op,
                    a: at(a),
                    b: at(b),
                },
                ReferenceNode::And { a, b } => ReferenceNode::And { a: at(a), b: at(b) },
                ReferenceNode::Not { value } => ReferenceNode::Not { value: at(value) },
                ReferenceNode::Select { condition, yes, no } => ReferenceNode::Select {
                    condition: at(condition),
                    yes: at(yes),
                    no: at(no),
                },
                ReferenceNode::Bits { value } => ReferenceNode::Bits { value: at(value) },
                ReferenceNode::FromBits { value, dtype } => ReferenceNode::FromBits {
                    value: at(value),
                    dtype,
                },
                ReferenceNode::Resize { value, dtype } => ReferenceNode::Resize {
                    value: at(value),
                    dtype,
                },
            };
            renumbered[ordinal] = Some(V {
                ordinal: nodes.len() as u32,
                ty: node.ty(),
            });
            nodes.push(node);
        }
        Self {
            nodes: nodes.into_boxed_slice(),
            output: renumbered[self.output.ordinal()].unwrap(),
            failures: Box::new([]),
        }
    }
}

/// The word type carrying the payload of a dtype.
pub fn word_type(dtype: DType) -> DType {
    if dtype == DType::U64 {
        DType::U64
    } else {
        DType::U32
    }
}

/// The bits of `dtype`'s word. An integer shift count is read as that word
/// (a negative count is a huge one) and must be below this width
/// ([`ScalarFailure::ShiftCount`]).
pub fn word_bits(dtype: DType) -> u32 {
    if word_type(dtype) == DType::U64 {
        64
    } else {
        32
    }
}
fn terminal(node: &ReferenceNode, get: impl Fn(V) -> ReferenceScalar) -> ReferenceScalar {
    // A word of either width, with the width of its operands.
    let words = |a: V, b: V| match (get(a), get(b)) {
        (ReferenceScalar::U32(a), ReferenceScalar::U32(b)) => (u64::from(a), u64::from(b), 32),
        (ReferenceScalar::U64(a), ReferenceScalar::U64(b)) => (a, b, 64),
        _ => panic!("non-word terminal"),
    };
    let word = |v| match get(v) {
        ReferenceScalar::U32(x) => u64::from(x),
        ReferenceScalar::U64(x) => x,
        _ => panic!("non-word terminal"),
    };
    let boolean = |v| {
        let ReferenceScalar::Bool(x) = get(v) else {
            panic!("non-Boolean terminal")
        };
        x
    };
    match *node {
        ReferenceNode::Input { .. } => unreachable!("input resolved by recipe invocation"),
        ReferenceNode::Constant(x) => x,
        ReferenceNode::Word { op, a, b } => {
            let (a, b, width) = words(a, b);
            let mask = u64::MAX >> (64 - width);
            let shift = |shifted: fn(u64, u32) -> Option<u64>| {
                assert!(b < width, "constructed word shift");
                shifted(a, b as u32).unwrap()
            };
            let value = match op {
                WordOp::Add => a.wrapping_add(b),
                WordOp::Sub => a.wrapping_sub(b),
                WordOp::And => a & b,
                WordOp::Or => a | b,
                WordOp::Xor => a ^ b,
                WordOp::Shl => shift(u64::checked_shl),
                WordOp::Shr => shift(u64::checked_shr),
            } & mask;
            ReferenceScalar::from_bits(if width == 64 { DType::U64 } else { DType::U32 }, value)
        }
        ReferenceNode::Compare { op, a, b } => {
            let (a, b, _) = words(a, b);
            ReferenceScalar::Bool(match op {
                CmpOp::Eq => a == b,
                CmpOp::Ne => a != b,
                CmpOp::Lt => a < b,
                CmpOp::Le => a <= b,
                CmpOp::Gt => a > b,
                CmpOp::Ge => a >= b,
            })
        }
        ReferenceNode::And { a, b } => ReferenceScalar::Bool(boolean(a) && boolean(b)),
        ReferenceNode::Not { value } => ReferenceScalar::Bool(!boolean(value)),
        ReferenceNode::Select { condition, yes, no } => {
            if boolean(condition) {
                get(yes)
            } else {
                get(no)
            }
        }
        ReferenceNode::Bits { value } => {
            let value = get(value);
            ReferenceScalar::from_bits(word_type(value.dtype()), value.bits())
        }
        ReferenceNode::FromBits { value, dtype } => ReferenceScalar::from_bits(dtype, word(value)),
        ReferenceNode::Resize { value, dtype } => ReferenceScalar::from_bits(dtype, word(value)),
    }
}
pub fn evaluate(
    recipe: &ReferenceRecipe,
    inputs: &[ReferenceScalar],
) -> Result<ReferenceScalar, ScalarFailure> {
    assert_eq!(
        inputs.len(),
        recipe
            .nodes
            .iter()
            .filter(|node| matches!(node, ReferenceNode::Input { .. }))
            .count(),
        "reference operand arity"
    );
    let mut values = Vec::with_capacity(recipe.nodes.len());
    for node in &recipe.nodes {
        values.push(match *node {
            ReferenceNode::Input { operand, dtype } => {
                let value = inputs[operand as usize];
                assert_eq!(value.dtype(), dtype, "reference operand type");
                value
            }
            _ => terminal(node, |v| values[v.ordinal()]),
        });
    }
    for &(predicate, failure) in &recipe.failures {
        if values[predicate.ordinal()] == ReferenceScalar::Bool(true) {
            return Err(failure);
        }
    }
    Ok(values[recipe.output.ordinal()])
}
const F32_TY: DType = DType::F32;
const U32_TY: DType = DType::U32;
const U64_TY: DType = DType::U64;
const I32_TY: DType = DType::I32;
#[derive(Default)]
struct RecipeBuilder {
    nodes: Vec<ReferenceNode>,
    interned: HashMap<ReferenceNode, V>,
    failures: Vec<(V, ScalarFailure)>,
}
impl RecipeBuilder {
    fn constant(&self, v: V) -> Option<ReferenceScalar> {
        if let ReferenceNode::Constant(x) = self.nodes[v.ordinal()] {
            Some(x)
        } else {
            None
        }
    }
    fn push(&mut self, ty: DType, mut node: ReferenceNode) -> V {
        // Constant propagation is performed by the same terminal evaluator; it
        // never introduces another host implementation of source arithmetic.
        if let ReferenceNode::Select { condition, yes, no } = node {
            if yes == no {
                return yes;
            }
            if let Some(ReferenceScalar::Bool(condition)) = self.constant(condition) {
                return if condition { yes } else { no };
            }
        }
        let operands = node.operands();
        if !operands.is_empty() && operands.iter().all(|&v| self.constant(v).is_some()) {
            node = ReferenceNode::Constant(terminal(&node, |v| self.constant(v).unwrap()));
        }
        if let Some(&v) = self.interned.get(&node) {
            assert_eq!(v.ty, ty);
            return v;
        }
        let v = V {
            ordinal: self.nodes.len().try_into().expect("recipe node capacity"),
            ty,
        };
        self.nodes.push(node.clone());
        self.interned.insert(node, v);
        v
    }
}
#[derive(Default)]
struct Recipe {
    builder: RefCell<RecipeBuilder>,
}
impl Recipe {
    fn input(&self, operand: u32, dtype: DType) -> V {
        self.push(dtype, ReferenceNode::Input { operand, dtype })
    }
    fn push(&self, ty: DType, node: ReferenceNode) -> V {
        self.builder.borrow_mut().push(ty, node)
    }
    fn constant(&self, v: ReferenceScalar) -> V {
        self.push(v.dtype(), ReferenceNode::Constant(v))
    }
    fn f(&self, x: u32) -> V {
        self.constant(ReferenceScalar::F32(x))
    }
    fn u(&self, x: u32) -> V {
        self.constant(ReferenceScalar::U32(x))
    }
    fn u64(&self, x: u64) -> V {
        self.constant(ReferenceScalar::U64(x))
    }
    fn i(&self, x: i32) -> V {
        self.constant(ReferenceScalar::I32(x))
    }
    fn boolean(&self, x: bool) -> V {
        self.constant(ReferenceScalar::Bool(x))
    }
    fn word(&self, op: WordOp, a: V, b: V) -> V {
        assert!(a.ty == U32_TY || a.ty == U64_TY);
        assert_eq!(b.ty, a.ty);
        self.push(a.ty, ReferenceNode::Word { op, a, b })
    }
    fn word_cmp(&self, op: CmpOp, a: V, b: V) -> V {
        assert!(a.ty == U32_TY || a.ty == U64_TY);
        assert_eq!(b.ty, a.ty);
        self.push(DType::Bool, ReferenceNode::Compare { op, a, b })
    }
    fn bits(&self, v: V) -> V {
        if v.ty == U32_TY || v.ty == U64_TY {
            v
        } else {
            self.push(U32_TY, ReferenceNode::Bits { value: v })
        }
    }
    fn typed(&self, v: V, dtype: DType) -> V {
        assert_eq!(v.ty, word_type(dtype));
        if dtype == v.ty {
            v
        } else {
            self.push(dtype, ReferenceNode::FromBits { value: v, dtype })
        }
    }
    fn resize(&self, v: V, dtype: DType) -> V {
        assert!(v.ty == U32_TY || v.ty == U64_TY);
        assert!(dtype == U32_TY || dtype == U64_TY);
        if v.ty == dtype {
            v
        } else {
            self.push(dtype, ReferenceNode::Resize { value: v, dtype })
        }
    }
    /// The 32-bit limbs of a U64 word, low first.
    fn limbs(&self, v: V) -> [V; 2] {
        assert_eq!(v.ty, U64_TY);
        let high = self.word(WordOp::Shr, v, self.u64(32));
        [self.resize(v, U32_TY), self.resize(high, U32_TY)]
    }
    /// The U64 word of two 32-bit limbs, low first.
    fn joined(&self, limbs: [V; 2]) -> V {
        let high = self.word(WordOp::Shl, self.resize(limbs[1], U64_TY), self.u64(32));
        self.word(WordOp::Or, self.resize(limbs[0], U64_TY), high)
    }
    fn and(&self, a: V, b: V) -> V {
        self.push(DType::Bool, ReferenceNode::And { a, b })
    }
    fn or(&self, a: V, b: V) -> V {
        self.not(self.and(self.not(a), self.not(b)))
    }
    fn not(&self, value: V) -> V {
        self.push(DType::Bool, ReferenceNode::Not { value })
    }
    fn select(&self, condition: V, yes: V, no: V) -> V {
        assert_eq!(condition.ty, DType::Bool);
        assert_eq!(yes.ty, no.ty);
        self.push(yes.ty, ReferenceNode::Select { condition, yes, no })
    }
    fn fail_if(&self, p: V, f: ScalarFailure) {
        self.builder.borrow_mut().failures.push((p, f));
    }
    fn finish(self, output: V) -> ReferenceRecipe {
        let b = self.builder.into_inner();
        ReferenceRecipe {
            nodes: b.nodes.into_boxed_slice(),
            output,
            failures: b.failures.into_boxed_slice(),
        }
    }
    fn bin(&self, op: BinaryOp, a: V, b: V) -> V {
        primitive::binary(
            self,
            match op {
                BinaryOp::Add => ast::BinaryOp::Add,
                BinaryOp::Sub => ast::BinaryOp::Sub,
                BinaryOp::Mul => ast::BinaryOp::Mul,
                BinaryOp::Div => ast::BinaryOp::Div,
            },
            a,
            b,
        )
    }
    fn bit(&self, op: BitOp, a: V, b: V) -> V {
        assert_eq!(a.ty, b.ty);
        let x = self.word(
            match op {
                BitOp::And => WordOp::And,
                BitOp::Shl => WordOp::Shl,
                BitOp::Shr => WordOp::Shr,
            },
            self.bits(a),
            self.bits(b),
        );
        self.typed(x, a.ty)
    }
    fn cmp(&self, op: CmpOp, a: V, b: V) -> V {
        primitive::compare(self, op, a, b)
    }
    fn cast(&self, value: V, to: DType) -> V {
        primitive::cast(self, value, to)
    }
    fn fbits(&self, value: V) -> V {
        assert_eq!(value.ty, F32_TY);
        self.bits(value)
    }
    fn from_bits(&self, value: V) -> V {
        self.typed(value, DType::F32)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ScalarKey {
    op: ScalarOp,
    operands: [DType; 3],
    len: u8,
}

impl ScalarKey {
    fn new(op: ScalarOp, operands: &[DType]) -> Self {
        assert!(
            operands.len() <= 3,
            "scalar recipe operand arity exceeds maximum (3): {}",
            operands.len()
        );
        let mut fixed = [DType::F32; 3];
        fixed[..operands.len()].copy_from_slice(operands);
        Self {
            op,
            operands: fixed,
            len: operands.len() as u8,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum RecipeKey {
    Scalar(ScalarKey),
    Code(crate::registry::CodeInterpretation, u32),
    FloatCode(crate::registry::FloatCodeFormat),
    GridCode(&'static crate::registry::GridCodes),
    SignedCode(u32),
}

fn cached_recipe(
    key: RecipeKey,
    build: impl FnOnce() -> ReferenceRecipe,
) -> &'static ReferenceRecipe {
    thread_local! {
        static LOCAL: RefCell<HashMap<RecipeKey, &'static ReferenceRecipe>> =
            RefCell::new(HashMap::new());
    }
    if let Some(recipe) = LOCAL.with(|local| local.borrow().get(&key).copied()) {
        return recipe;
    }
    static RECIPES: OnceLock<Mutex<HashMap<RecipeKey, &'static OnceLock<ReferenceRecipe>>>> =
        OnceLock::new();
    let slot = {
        let mut cache = RECIPES
            .get_or_init(Mutex::default)
            .lock()
            .expect("reference recipe cache poisoned");
        *cache
            .entry(key.clone())
            .or_insert_with(|| Box::leak(Box::new(OnceLock::new())))
    };
    let recipe = slot.get_or_init(build);
    LOCAL.with(|local| {
        local.borrow_mut().insert(key, recipe);
    });
    recipe
}

pub fn scalar_recipe(op: ScalarOp, operands: &[DType]) -> &'static ReferenceRecipe {
    cached_recipe(RecipeKey::Scalar(ScalarKey::new(op, operands)), || {
        let b = Recipe::default();
        let inputs: Vec<_> = operands
            .iter()
            .enumerate()
            .map(|(i, &d)| b.input(i as u32, d))
            .collect();
        let output = primitive::operation(&b, op, &inputs);
        b.finish(output)
    })
}

/// Interpret the bits of one registry code. This is the same terminal recipe
/// consumed by packed reference reads and kernel construction.
pub fn code_recipe(
    interpretation: &crate::registry::CodeInterpretation,
    bits: u32,
) -> &'static ReferenceRecipe {
    assert!((1..=32).contains(&bits), "code width is invalid");
    cached_recipe(RecipeKey::Code(interpretation.clone(), bits), || {
        let b = Recipe::default();
        let input = b.input(0, DType::U32);
        let word = code_word(&b, interpretation, input, bits);
        let out = b.typed(word, DType::I32);
        b.finish(out)
    })
}

/// A signed bias's code (`DecodeStep::SignedCode`): code `code` (operand 0),
/// negated where bit `bit` of `raw` (operand 1) is set.
pub fn signed_code_recipe(bit: u32) -> &'static ReferenceRecipe {
    assert!(bit < 32, "a sign bit of a word");
    cached_recipe(RecipeKey::SignedCode(bit), || {
        let b = Recipe::default();
        let code = b.bits(b.input(0, DType::I32));
        let raw = b.input(1, DType::U32);
        let sign = b.word(WordOp::And, b.word(WordOp::Shr, raw, b.u(bit)), b.u(1));
        let word = b.select(
            b.word_cmp(CmpOp::Eq, sign, b.u(1)),
            b.word(WordOp::Sub, b.u(0), code),
            code,
        );
        let out = b.typed(word, DType::I32);
        b.finish(out)
    })
}

/// The word of `interpretation`'s value of the low `bits` bits of `input`.
fn code_word(
    b: &Recipe,
    interpretation: &crate::registry::CodeInterpretation,
    input: V,
    bits: u32,
) -> V {
    use crate::registry::CodeInterpretation;
    let mask = u32::MAX >> (32 - bits);
    let raw = b.word(WordOp::And, input, b.u(mask));
    match interpretation {
        CodeInterpretation::Unsigned => raw,
        CodeInterpretation::TwosComplement => {
            let sign = b.u(1 << (bits - 1));
            b.word(WordOp::Sub, b.word(WordOp::Xor, raw, sign), sign)
        }
        CodeInterpretation::Offset(offset) => b.word(WordOp::Sub, raw, b.u(*offset as u32)),
        CodeInterpretation::Odd(offset) => b.word(
            WordOp::Add,
            b.word(WordOp::Shl, raw, b.u(1)),
            b.u((1 - 2 * *offset) as u32),
        ),
        CodeInterpretation::Table(codebook) => {
            let table = codebook.values;
            assert_eq!(
                table.len() as u64,
                1u64 << bits,
                "code table must cover its codes"
            );
            let mut value = b.u(i32::from(table[0]) as u32);
            for (i, &entry) in table.iter().enumerate().skip(1) {
                value = b.select(
                    b.word_cmp(CmpOp::Eq, raw, b.u(i as u32)),
                    b.u(i32::from(entry) as u32),
                    value,
                );
            }
            value
        }
    }
}

/// The code of a vector-coded value (`GridCodes::code`) from its entry
/// (operand 0) and its lane (operand 1, below `GRID_VALUES`), in ordinary
/// word operations: the grid is finite registry data, expanded into
/// comparisons and selections before kernel closure like a code table.
pub fn grid_code_recipe(grid: &'static crate::registry::GridCodes) -> &'static ReferenceRecipe {
    use crate::registry::GridSigns;
    cached_recipe(RecipeKey::GridCode(grid), || {
        let b = Recipe::default();
        let entry = b.input(0, DType::U32);
        let lane = b.input(1, DType::U32);
        let lane_shift = grid.lanes().trailing_zeros();
        assert_eq!(1 << lane_shift, grid.lanes(), "grid lanes are a power of two");
        // The index this lane reads: index `lane / lanes` of the entry.
        let mut shift = b.u(0);
        for which in 1..grid.indices() {
            shift = b.select(
                b.word_cmp(
                    CmpOp::Eq,
                    b.word(WordOp::Shr, lane, b.u(lane_shift)),
                    b.u(which),
                ),
                b.u(which * grid.index_bits()),
                shift,
            );
        }
        let index = b.word(
            WordOp::And,
            b.word(WordOp::Shr, entry, shift),
            b.u((1 << grid.index_bits()) - 1),
        );
        // The point's magnitudes as two words of four lanes each.
        let half = |high: bool| {
            let word = |point: u64| (if high { point >> 32 } else { point }) as u32;
            let mut value = b.u(word(grid.points().point(0)));
            for i in 1..grid.points().len() {
                value = b.select(
                    b.word_cmp(CmpOp::Eq, index, b.u(i as u32)),
                    b.u(word(grid.points().point(i))),
                    value,
                );
            }
            value
        };
        let sub = b.word(WordOp::And, lane, b.u(grid.lanes() - 1));
        let point = if grid.lanes() > 4 {
            b.select(b.word_cmp(CmpOp::Lt, sub, b.u(4)), half(false), half(true))
        } else {
            half(false)
        };
        let magnitude = b.word(
            WordOp::And,
            b.word(
                WordOp::Shr,
                point,
                b.word(WordOp::Shl, b.word(WordOp::And, sub, b.u(3)), b.u(3)),
            ),
            b.u(0xff),
        );
        let sign_bits = grid.signs.bits();
        let signs = b.word(
            WordOp::And,
            b.word(WordOp::Shr, entry, b.u(grid.sign_bit())),
            b.u((1 << sign_bits) - 1),
        );
        let code = match grid.signs {
            // Point bytes of two's complement values.
            GridSigns::None => b.word(
                WordOp::Sub,
                b.word(WordOp::Xor, magnitude, b.u(0x80)),
                b.u(0x80),
            ),
            GridSigns::ParityPlus7 | GridSigns::Explicit8 => {
                // Seven sign bits and their even-parity eighth, or eight.
                let signs = if grid.signs == GridSigns::ParityPlus7 {
                    let mut parity = signs;
                    for fold in [4, 2, 1] {
                        parity =
                            b.word(WordOp::Xor, parity, b.word(WordOp::Shr, parity, b.u(fold)));
                    }
                    b.word(
                        WordOp::Or,
                        signs,
                        b.word(
                            WordOp::Shl,
                            b.word(WordOp::And, parity, b.u(1)),
                            b.u(sign_bits),
                        ),
                    )
                } else {
                    signs
                };
                let negative = b.word(WordOp::And, b.word(WordOp::Shr, signs, lane), b.u(1));
                b.select(
                    b.word_cmp(CmpOp::Eq, negative, b.u(1)),
                    b.word(WordOp::Sub, b.u(0), magnitude),
                    magnitude,
                )
            }
        };
        // `2^e v ± 1`: minus where the delta bit is set.
        let code = match grid.delta {
            Some(exponent) => {
                let delta = b.word(
                    WordOp::And,
                    b.word(WordOp::Shr, entry, b.u(grid.delta_bit())),
                    b.u(1),
                );
                let scaled = b.word(WordOp::Shl, code, b.u(exponent));
                b.select(
                    b.word_cmp(CmpOp::Eq, delta, b.u(1)),
                    b.word(WordOp::Sub, scaled, b.u(1)),
                    b.word(WordOp::Add, scaled, b.u(1)),
                )
            }
            None => code,
        };
        let out = b.typed(code, DType::I32);
        b.finish(out)
    })
}

/// Floating code formats are finite registry data. Expand their exact payload
/// table into ordinary word comparisons and selections before kernel closure.
pub fn float_code_recipe(format: crate::registry::FloatCodeFormat) -> &'static ReferenceRecipe {
    cached_recipe(RecipeKey::FloatCode(format), || {
        let b = Recipe::default();
        let input = b.input(0, DType::U32);
        let count = 1u32 << format.bits();
        let raw = b.word(WordOp::And, input, b.u(count - 1));
        let mut out = b.f(format.decode(0).to_bits());
        for code in 1..count {
            out = b.select(
                b.word_cmp(CmpOp::Eq, raw, b.u(code)),
                b.f(format.decode(code).to_bits()),
                out,
            );
        }
        b.finish(out)
    })
}

fn transcendental(b: &Recipe, op: MathOp, input: V) -> V {
    let original = input.ty;
    let x = b.cast(input, F32_TY);
    let result = match op {
        MathOp::Exp => exp(b, x),
        MathOp::Exp2 => exp2(b, x),
        MathOp::Log => log(b, x),
        MathOp::Sin => primitive::sine_or_cosine(b, x, false),
        MathOp::Cos => primitive::sine_or_cosine(b, x, true),
        _ => unreachable!("non-transcendental operation"),
    };
    b.cast(result, original)
}

/// Quantization starts with the lexer's parsed F64 bits, never with F32.
pub fn float_literal(dtype: DType, value: f64) -> ReferenceScalar {
    primitive::literal(dtype, value.to_bits())
}
pub fn integer_literal(dtype: DType, value: i128) -> ReferenceScalar {
    primitive::integer_literal(dtype, value)
}
/// The meaning of a quantity cast to a float dtype: the exact integer rounded
/// once to nearest-even, overflowing to a signed infinity.
pub fn integer_to_float(dtype: DType, value: &num_bigint::BigInt) -> ReferenceScalar {
    assert!(
        dtype.is_float(),
        "integer_to_float target must be a float dtype"
    );
    primitive::integer_to_float(dtype, value)
}

pub fn digest() -> [u8; 32] {
    // The semantic revision covers the terminal constructors and finite scalar
    // algorithms, as well as the ordered transcendental coefficients below.
    static DIGEST: OnceLock<[u8; 32]> = OnceLock::new();
    *DIGEST.get_or_init(|| {
        let mut hash = Sha256::new();
        hash.update(VERSION.as_bytes());
        hash.update(include_bytes!("reference_math/primitive.rs"));
        hash.update(include_bytes!("reference_math.rs"));
        hash.finalize().into()
    })
}

// Base-two exponential has its own range reduction. Its source recipe does
// not first round the entire x*ln(2), which would lose the exact integer scale.
// The bounded fraction uses the existing F32 exponential recipe; power-of-two
// scaling and exceptional values are constructed from owned payload operations.
fn exp2(b: &Recipe, x: V) -> V {
    let bits = b.fbits(x);
    let magnitude = b.bit(BitOp::And, bits, b.u(0x7fffffff));
    let nan = b.cmp(CmpOp::Gt, magnitude, b.u(0x7f800000));
    let overflow = b.cmp(CmpOp::Ge, x, b.f(128f32.to_bits()));
    let underflow = b.cmp(CmpOp::Le, x, b.f((-150f32).to_bits()));
    let safe = b.select(b.or(nan, b.or(overflow, underflow)), b.f(0), x);
    let rounded = primitive::operation(b, ScalarOp::Math(MathOp::Rint), &[safe]);
    let k = b.cast(rounded, I32_TY);
    let fraction = b.bin(BinaryOp::Sub, safe, rounded);
    let hi = b.bin(BinaryOp::Mul, fraction, b.f(0x3f317200));
    let lo = b.bin(BinaryOp::Mul, fraction, b.f(0x35bfbe8e));
    let y = exp(b, b.bin(BinaryOp::Add, hi, lo));
    let deep = b.cmp(CmpOp::Lt, k, b.i(-126));
    let top = b.cmp(CmpOp::Eq, k, b.i(128));
    let scale_k = b.select(top, b.i(127), k);
    let field = b.bin(
        BinaryOp::Add,
        scale_k,
        b.select(deep, b.i(127 + 24), b.i(127)),
    );
    let scale = b.from_bits(b.bit(BitOp::Shl, b.cast(field, U32_TY), b.u(23)));
    let result = b.bin(BinaryOp::Mul, y, scale);
    let result = b.select(deep, b.bin(BinaryOp::Mul, result, b.f(0x33800000)), result);
    let result = b.select(
        top,
        b.bin(BinaryOp::Mul, result, b.f(2f32.to_bits())),
        result,
    );
    let result = b.select(
        overflow,
        b.f(0x7f800000),
        b.select(underflow, b.f(0), result),
    );
    b.select(nan, b.f(0x7fc00000), result)
}

// Sun/FreeBSD e_expf.c, expressed with explicit f32 operations and bit-built
// scales so the sequence is identical on every backend. Every branch is
// evaluated eagerly; its float-to-int conversion saturates outside the branch.
fn exp(b: &Recipe, x: V) -> V {
    let bits = b.fbits(x);
    let abs_bits = b.bit(BitOp::And, bits, b.u(0x7fff_ffff));
    let negative = b.cmp(CmpOp::Ne, b.bit(BitOp::And, bits, b.u(0x8000_0000)), b.u(0));
    let nan = b.cmp(CmpOp::Gt, abs_bits, b.u(0x7f80_0000));
    // x > o_threshold, including +inf; x < u_threshold, including -inf.
    let overflow = b.and(
        b.not(negative),
        b.cmp(CmpOp::Ge, abs_bits, b.u(0x42b1_7218)),
    );
    let underflow = b.and(negative, b.cmp(CmpOp::Gt, abs_bits, b.u(0x42cf_f1b5)));
    let reduces = b.cmp(CmpOp::Gt, abs_bits, b.u(0x3eb1_7218));
    let medium = b.cmp(CmpOp::Lt, abs_bits, b.u(0x3f85_1592));
    let tiny = b.cmp(CmpOp::Lt, abs_bits, b.u(0x3900_0000));

    // 0.5 ln2 < |x| < 1.5 ln2: hi = x - ln2HI[xsb], lo = ln2LO[xsb], k = 1-2xsb.
    let medium_hi = b.bin(
        BinaryOp::Sub,
        x,
        b.select(negative, b.f(0xbf31_7200), b.f(0x3f31_7200)),
    );
    let medium_lo = b.select(negative, b.f(0xb5bf_be8e), b.f(0x35bf_be8e));
    let medium_k = b.select(negative, b.i(-1), b.i(1));
    // Otherwise k = (int)(invln2*x + halF[xsb]), hi = x - k*ln2HI, lo = k*ln2LO.
    let half = b.select(negative, b.f(0xbf00_0000), b.f(0x3f00_0000));
    let large_k = b.cast(
        b.bin(
            BinaryOp::Add,
            b.bin(BinaryOp::Mul, b.f(0x3fb8_aa3b), x),
            half,
        ),
        I32_TY,
    );
    let large_kf = b.cast(large_k, F32_TY);
    let large_hi = b.bin(
        BinaryOp::Sub,
        x,
        b.bin(BinaryOp::Mul, large_kf, b.f(0x3f31_7200)),
    );
    let large_lo = b.bin(BinaryOp::Mul, large_kf, b.f(0x35bf_be8e));
    let hi = b.select(medium, medium_hi, large_hi);
    let lo = b.select(medium, medium_lo, large_lo);
    let k = b.select(reduces, b.select(medium, medium_k, large_k), b.i(0));
    let r = b.select(reduces, b.bin(BinaryOp::Sub, hi, lo), x);

    let one = b.f(0x3f80_0000);
    let two = b.f(0x4000_0000);
    let t = b.bin(BinaryOp::Mul, r, r);
    let c = b.bin(
        BinaryOp::Sub,
        r,
        b.bin(
            BinaryOp::Mul,
            t,
            b.bin(
                BinaryOp::Add,
                b.f(0x3e2a_aa8f),
                b.bin(BinaryOp::Mul, t, b.f(0xbb35_5215)),
            ),
        ),
    );
    let rc = b.bin(BinaryOp::Mul, r, c);
    // k == 0: one-((x*c)/(c-2.0)-x)
    let unreduced = b.bin(
        BinaryOp::Sub,
        one,
        b.bin(
            BinaryOp::Sub,
            b.bin(BinaryOp::Div, rc, b.bin(BinaryOp::Sub, c, two)),
            r,
        ),
    );
    // Otherwise y = one-((lo-(x*c)/(2.0-c))-hi), scaled by 2^k.
    let y = b.bin(
        BinaryOp::Sub,
        one,
        b.bin(
            BinaryOp::Sub,
            b.bin(
                BinaryOp::Sub,
                lo,
                b.bin(BinaryOp::Div, rc, b.bin(BinaryOp::Sub, two, c)),
            ),
            hi,
        ),
    );
    // k >= -125: y*twopk, and k == 128: y*2.0F*0x1p127F.
    // k < -125: y*twopk*twom100 with twopk = 2^(k+100).
    let deep = b.cmp(CmpOp::Lt, k, b.i(-125));
    let field = b.bin(BinaryOp::Add, k, b.select(deep, b.i(0x7f + 100), b.i(0x7f)));
    let twopk = b.from_bits(b.bit(BitOp::Shl, b.cast(field, U32_TY), b.u(23)));
    let scaled = b.bin(BinaryOp::Mul, y, twopk);
    let scaled = b.select(deep, b.bin(BinaryOp::Mul, scaled, b.f(0x0d80_0000)), scaled);
    let scaled = b.select(
        b.cmp(CmpOp::Eq, k, b.i(128)),
        b.bin(
            BinaryOp::Mul,
            b.bin(BinaryOp::Mul, y, two),
            b.f(0x7f00_0000),
        ),
        scaled,
    );
    let ordinary = b.select(b.cmp(CmpOp::Eq, k, b.i(0)), unreduced, scaled);
    let ordinary = b.select(tiny, b.bin(BinaryOp::Add, one, x), ordinary);
    let ordinary = b.select(overflow, b.f(0x7f80_0000), ordinary);
    let ordinary = b.select(underflow, b.f(0), ordinary);
    b.select(nan, b.f(0x7fc0_0000), ordinary)
}

// Sun/FreeBSD logf with exact bit normalization of subnormals.
fn log(b: &Recipe, x: V) -> V {
    let original_bits = b.fbits(x);
    let abs_bits = b.bit(BitOp::And, original_bits, b.u(0x7fff_ffff));
    let sign = b.cmp(
        CmpOp::Ne,
        b.bit(BitOp::And, original_bits, b.u(0x8000_0000)),
        b.u(0),
    );
    let zero = b.cmp(CmpOp::Eq, abs_bits, b.u(0));
    let special = b.cmp(CmpOp::Ge, abs_bits, b.u(0x7f80_0000));
    let subnormal = b.and(
        b.cmp(CmpOp::Ne, abs_bits, b.u(0)),
        b.cmp(CmpOp::Lt, abs_bits, b.u(0x0080_0000)),
    );
    let scaled = b.bin(BinaryOp::Mul, x, b.f(0x4c00_0000));
    let work = b.select(subnormal, scaled, x);
    let mut ix = b.fbits(work);
    ix = b.bin(BinaryOp::Add, ix, b.u(0x004a_fb0d));
    let exponent = b.bit(BitOp::Shr, ix, b.u(23));
    let mut k = b.bin(BinaryOp::Sub, b.cast(exponent, I32_TY), b.i(127));
    k = b.select(subnormal, b.bin(BinaryOp::Sub, k, b.i(25)), k);
    ix = b.bin(
        BinaryOp::Add,
        b.bit(BitOp::And, ix, b.u(0x007f_ffff)),
        b.u(0x3f35_04f3),
    );
    let normalized = b.from_bits(ix);
    let one = b.f(0x3f80_0000);
    let fv = b.bin(BinaryOp::Sub, normalized, one);
    let s = b.bin(
        BinaryOp::Div,
        fv,
        b.bin(BinaryOp::Add, b.f(0x4000_0000), fv),
    );
    let z = b.bin(BinaryOp::Mul, s, s);
    let w = b.bin(BinaryOp::Mul, z, z);
    let t1 = b.bin(
        BinaryOp::Mul,
        w,
        b.bin(
            BinaryOp::Add,
            b.f(0x3ecc_ce13),
            b.bin(BinaryOp::Mul, w, b.f(0x3e78_9e26)),
        ),
    );
    let t2 = b.bin(
        BinaryOp::Mul,
        z,
        b.bin(
            BinaryOp::Add,
            b.f(0x3f2a_aaaa),
            b.bin(BinaryOp::Mul, w, b.f(0x3e91_e9ee)),
        ),
    );
    let r = b.bin(BinaryOp::Add, t2, t1);
    let hfsq = b.bin(
        BinaryOp::Mul,
        b.f(0x3f00_0000),
        b.bin(BinaryOp::Mul, fv, fv),
    );
    let dk = b.cast(k, F32_TY);
    let result = b.bin(
        BinaryOp::Add,
        b.bin(
            BinaryOp::Sub,
            b.bin(
                BinaryOp::Add,
                b.bin(BinaryOp::Mul, s, b.bin(BinaryOp::Add, hfsq, r)),
                b.bin(BinaryOp::Mul, dk, b.f(0x3717_f7d1)),
            ),
            hfsq,
        ),
        b.bin(
            BinaryOp::Add,
            fv,
            b.bin(BinaryOp::Mul, dk, b.f(0x3f31_7180)),
        ),
    );
    let invalid = b.or(sign, b.cmp(CmpOp::Gt, abs_bits, b.u(0x7f80_0000)));
    let result = b.select(special, x, result);
    let result = b.select(invalid, b.f(0x7fc0_0000), result);
    b.select(zero, b.f(0xff80_0000), result)
}
