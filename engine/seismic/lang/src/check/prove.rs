//! The checker's single private arithmetic derivation owner (spec §24.5 R15).
//!
//! Every symbolic integer of the checker is an `IntExpr` in the definition's
//! arena. A proof normalizes the nodes it inspects into a transient
//! polynomial form over symbol atoms (with floor quotients and remainders as
//! opaque atoms), rewrites under the facts, and discards the form when it
//! returns. The form is never stored on a checked datum, never crosses a
//! module boundary, and every value the checker keeps is re-interned into the
//! arena through [`intern`].
//!
//! Dimensions and Index quantities carry their declared bounds. Source words
//! carry their dtype bounds independently of exact operation meaning. The owner
//! establishes `e >= 0` and `e == 0` under scoped premises by
//! rewriting quotients and remainders through `x = c * (x / c) + x % c` and
//! bounding atoms that carry an upper bound. It is sound and incomplete: a
//! unresolved derivation is a residual for the consumer's static/runtime policy,
//! never a refutation. Source value construction does not invoke this search.

use crate::expr::poly::{intern, normalize_int, single_atom_of, Atom, Monomial, Poly};
use crate::expr::{
    AnyExpr, ArenaId, BinaryOp, BoolExpr, CmpOp, ExprArena, IntExpr, NaryOp, NodeView, ScalarOperand, SymbolId,
};
use crate::types::{DType, ValueType};
use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

// ---------------------------------------------------------------------------
// Public (crate) surface over nodes
// ---------------------------------------------------------------------------

/// The constant value of a node, when it has one.
/// The inclusive range of an integer word of `dtype`; none for any other
/// scalar.
fn word_bounds(arena: &mut ExprArena, dtype: DType) -> Option<(IntExpr, IntExpr)> {
    let (lo, hi) = dtype.integer_bounds()?;
    let int = |arena: &mut ExprArena, value: i128| match i64::try_from(value) {
        Ok(value) => arena.int(value),
        Err(_) => arena.int_exact(crate::expr::BigInt::from(value)),
    };
    Some((int(arena, lo), int(arena, hi)))
}

pub(crate) fn constant(arena: &ExprArena, e: IntExpr) -> Option<i64> {
    normalize_int(arena, e).as_constant()
}

pub(crate) fn is_zero(arena: &ExprArena, e: IntExpr) -> bool {
    normalize_int(arena, e).is_zero()
}

/// Whether two nodes denote the same integer as polynomials (no facts).
pub(crate) fn same(arena: &ExprArena, a: IntExpr, b: IntExpr) -> bool {
    let (a, b) = (normalize_int(arena, a), normalize_int(arena, b));
    a.valid && b.valid && a == b
}

/// Every symbol mentioned by `e`.
pub(crate) fn symbols(arena: &ExprArena, e: IntExpr) -> Vec<SymbolId> {
    arena.free_symbols(AnyExpr::Int(e))
}

pub(crate) fn mentions(arena: &ExprArena, e: IntExpr, symbol: SymbolId) -> bool {
    arena.free_symbols(AnyExpr::Int(e)).contains(&symbol)
}

/// Exact reached scalar meaning. Unchanged facts share an arena-bound DAG memo;
/// new facts or successful proof evidence invalidate reached reductions.
pub(crate) fn canonical_with_facts(arena: &mut ExprArena, facts: &Facts, e: IntExpr) -> IntExpr {
    canonical_many_with_facts(arena, facts, &[e])[0]
}

pub(crate) fn canonical_many_with_facts(
    arena: &mut ExprArena,
    facts: &Facts,
    expressions: &[IntExpr],
) -> Vec<IntExpr> {
    let mut normal = ReachedScalarNormalForm::new(arena, facts);
    expressions.iter().map(|e| normal.value(*e).0).collect()
}

/// One fact world's exact equalities: the one owner shared by proof and
/// reached scalar normalization. What an equation implies about one quotient
/// or remainder atom depends on that atom and the equations alone, so each
/// is derived once per world.
#[derive(Debug)]
struct ExactZeros {
    /// The arena whose normal forms the equations are.
    arena: ArenaId,
    zeros: Rc<Vec<Poly>>,
    zero_atoms: Rc<HashSet<Atom>>,
    /// Quotient atom -> its quotient/remainder-free exact replacement.
    quotients: RefCell<HashMap<Atom, Option<Poly>>>,
    /// Remainder atom -> whether an equation establishes it is zero.
    remainders: RefCell<HashMap<Atom, bool>>,
    /// The equations' pivot rows, reduced once on first use.
    span: OnceCell<BTreeMap<Monomial, Poly>>,
}

impl ExactZeros {
    fn new(arena: ArenaId, zeros: Vec<Poly>) -> ExactZeros {
        let zero_atoms = zeros.iter().filter_map(single_atom_of).collect();
        ExactZeros {
            arena,
            zeros: Rc::new(zeros),
            zero_atoms: Rc::new(zero_atoms),
            quotients: RefCell::default(),
            remainders: RefCell::default(),
            span: OnceCell::new(),
        }
    }

    /// Whether `apply` can change a monomial containing `atom`.
    fn active(&self, atom: &Atom) -> bool {
        if self.zero_atoms.contains(atom) {
            return true;
        }
        if self.zeros.is_empty() {
            return false;
        }
        match atom {
            Atom::Quot(numerator, denominator) => denominator
                .as_constant()
                .filter(|d| *d > 0)
                .is_some_and(|divisor| {
                    self.quotient(atom, numerator, denominator).is_some()
                        || self.divides(numerator, divisor)
                }),
            Atom::Rem(numerator, denominator) => denominator
                .as_constant()
                .filter(|d| *d > 0)
                .is_some_and(|divisor| self.zero_remainder(atom, numerator, divisor)),
            Atom::Symbol(_) | Atom::Foreign(_) => false,
        }
    }

    /// `goal == 0` is a linear combination of the equations.
    fn spans(&self, goal: Poly) -> bool {
        in_zero_span(goal, self.span.get_or_init(|| zero_span_basis(&self.zeros)))
    }

    /// Exact stored equations may expose an integral quotient: one
    /// quotient/remainder-free replacement, never a new division.
    fn quotient(&self, atom: &Atom, numerator: &Poly, denominator: &Poly) -> Option<Poly> {
        if let Some(known) = self.quotients.borrow().get(atom) {
            return known.clone();
        }
        let candidate = self
            .zeros
            .iter()
            .flat_map(|zero| [numerator.add(zero), numerator.sub(zero)])
            .find_map(|equivalent| {
                let quotient = equivalent.divide_exactly(denominator)?;
                (quotient.valid
                    && quotient
                        .atoms()
                        .iter()
                        .all(|atom| !matches!(atom, Atom::Quot(..) | Atom::Rem(..))))
                .then_some(quotient)
            });
        self.quotients
            .borrow_mut()
            .insert(atom.clone(), candidate.clone());
        candidate
    }

    /// A known multiple of a positive constant is also a multiple of every
    /// positive divisor of that constant. Require identical exact numerators;
    /// unrelated remainders contribute no facts.
    fn zero_remainder(&self, atom: &Atom, n: &Poly, divisor: i64) -> bool {
        if let Some(known) = self.remainders.borrow().get(atom) {
            return *known;
        }
        let zeros = &self.zeros;
        let implied = zeros.iter().any(|zero| {
            let Some(Atom::Rem(known_n, known_d)) = single_atom_of(zero) else {
                return false;
            };
            let Some(multiple) = known_d.as_constant().filter(|value| *value > 0) else {
                return false;
            };
            if multiple % divisor != 0 {
                return false;
            }
            if *known_n == *n {
                return true;
            }
            // For example W=16*C and W%32=0 imply C%2=0, and so does
            // V=C with them. Cancellation uses only exact zero relations.
            let factor = Poly::constant(multiple / divisor);
            let difference = known_n.sub(&n.mul(&factor));
            difference.valid && (difference.is_zero() || self.spans(difference))
        });
        self.remainders.borrow_mut().insert(atom.clone(), implied);
        implied
    }

    /// `divisor` divides `n`: its remainder vanishes as a polynomial or is
    /// a remainder atom an equation establishes zero.
    fn divides(&self, n: &Poly, divisor: i64) -> bool {
        let remainder = n.rem(&Poly::constant(divisor));
        if remainder.is_zero() {
            return true;
        }
        let Some(atom) = single_atom_of(&remainder) else {
            return false;
        };
        match &atom {
            Atom::Rem(numerator, _) => self.zero_remainder(&atom, numerator, divisor),
            _ => false,
        }
    }

    fn apply(&self, e: Poly) -> Poly {
        let mut e = e;
        // Substituting zero for an opaque atom removes precisely the
        // monomials containing it. Do this once, rather than rebuilding every
        // polynomial for every zero fact, including atoms absent from it.
        // A symbol inside a quotient or remainder is still a different atom.
        if !e.valid && !self.zero_atoms.is_empty() {
            e.terms.clear();
        } else {
            e.terms
                .retain(|monomial, _| !monomial.keys().any(|atom| self.zero_atoms.contains(atom)));
        }
        if self.zeros.is_empty() {
            return e;
        }
        for atom in e.atoms() {
            let Atom::Quot(numerator, denominator) = &atom else {
                continue;
            };
            if denominator.as_constant().is_none_or(|d| d <= 0) {
                continue;
            }
            if let Some(candidate) = self.quotient(&atom, numerator, denominator) {
                let substituted = e.subst(&atom, &candidate);
                if substituted.valid {
                    e = substituted;
                }
            }
        }
        // `d * (n / d)` is `n` when `d` divides `n`: `16 * C == W` and
        // `W % 32 == 0` make `2 * (C / 2)` exactly `C`. Only a multiple of
        // `d` times the quotient has a quotient-free form.
        for atom in e.atoms() {
            let Atom::Quot(numerator, denominator) = &atom else {
                continue;
            };
            let Some(divisor) = denominator.as_constant().filter(|d| *d > 0) else {
                continue;
            };
            if !self.divides(numerator, divisor) {
                continue;
            }
            let mut rewritten = Poly::default();
            for (monomial, coefficient) in &e.terms {
                let mut term = Poly::default();
                if monomial.get(&atom) == Some(&1) && coefficient % divisor == 0 {
                    let mut cofactor = monomial.clone();
                    cofactor.remove(&atom);
                    term.insert(cofactor, coefficient / divisor);
                    term = term.mul(numerator);
                } else {
                    term.insert(monomial.clone(), *coefficient);
                }
                rewritten = rewritten.add(&term);
            }
            if rewritten.valid {
                e = rewritten;
            }
        }
        for atom in e.atoms() {
            let Atom::Rem(n, d) = &atom else {
                continue;
            };
            let Some(divisor) = d.as_constant().filter(|value| *value > 0) else {
                continue;
            };
            if self.zero_remainder(&atom, n, divisor) {
                if e.valid {
                    e.terms.retain(|monomial, _| !monomial.contains_key(&atom));
                } else {
                    e.terms.clear();
                }
            }
        }
        e
    }
}

struct ReachedScalarNormalForm<'a> {
    arena: &'a mut ExprArena,
    facts: &'a Facts,
    world: ReachedScalarWorld,
    required: bool,
}

#[derive(Clone, Debug)]
struct ReachedScalarWorld {
    exact: Rc<ExactZeros>,
    memo: Rc<RefCell<HashMap<IntExpr, (IntExpr, bool)>>>,
}

impl<'a> ReachedScalarNormalForm<'a> {
    fn new(arena: &'a mut ExprArena, facts: &'a Facts) -> Self {
        // The constant handle includes the arena's identity. In particular,
        // empty facts reused with two arenas cannot share reached node results.
        let owner = arena.int(0);
        let existing = facts.caches().scalar_cache.borrow().get(&owner).cloned();
        let world = existing.unwrap_or_else(|| {
            let world = ReachedScalarWorld {
                exact: Engine::new(arena, facts).exact,
                memo: Rc::default(),
            };
            facts.caches().scalar_cache.borrow_mut().insert(owner, world.clone());
            world
        });
        Self {
            arena,
            facts,
            world,
            required: false,
        }
    }

    fn for_obligation(arena: &'a mut ExprArena, facts: &'a Facts) -> Self {
        let mut normal = Self::new(arena, facts);
        // Mandatory candidate proofs can learn signs while this traversal runs.
        // Do not publish a partially reached traversal into the optional cache.
        normal.world.memo = Rc::default();
        normal.required = true;
        normal
    }

    fn nonnegative(&mut self, value: IntExpr) -> bool {
        if self.required { nonneg(self.arena, self.facts, value) }
        else { established_nonnegative(self.arena, self.facts, value) }
    }

    fn word_range(&mut self, value: IntExpr, dtype: DType) -> bool {
        let Some((lower, upper)) = word_bounds(self.arena, dtype) else {
            return false;
        };
        let from_lower = self.arena.int_sub(value, lower);
        let to_upper = self.arena.int_sub(upper, value);
        self.nonnegative(from_lower) && self.nonnegative(to_upper)
    }

    fn typed_value(&mut self, original: IntExpr, operation: crate::reference_math::ScalarOp,
        operands: &[ScalarOperand]) -> (IntExpr, bool)
    {
        use crate::reference_math::ScalarOp;
        use crate::intrinsics::MathOp;
        use crate::syntax::ast::{BinaryOp as SourceBinary, UnaryOp as SourceUnary};
        let mut reached = Vec::with_capacity(operands.len());
        let mut children_defined = true;
        for operand in operands {
            match *operand {
                ScalarOperand::Word { dtype, value } => {
                    let (value, defined) = self.value(value);
                    children_defined &= defined;
                    reached.push(ScalarOperand::Word { dtype, value });
                }
                ScalarOperand::Scalar(value) => {
                    children_defined &= self.arena.is_total(AnyExpr::Scalar(value));
                    reached.push(ScalarOperand::Scalar(value));
                }
            }
        }
        let defined = self.arena.scalar_integer_defined(original);
        let continued = self.facts.boolean(self.arena, defined);
        if !(self.arena.is_total(original.into()) || continued) || !(children_defined || continued) {
            return (original, false);
        }
        let types = reached.iter().map(|operand| operand.dtype(self.arena)).collect::<Vec<_>>();
        let dtype = crate::reference_math::scalar_recipe(operation, &types).output().ty();
        let words = reached.iter().map(|operand| match operand {
            ScalarOperand::Word { value, .. } => Some(*value),
            ScalarOperand::Scalar(_) => None,
        }).collect::<Option<Vec<_>>>();
        let operands_in_range = reached.iter().all(|operand| match *operand {
            ScalarOperand::Word { dtype, value } => self.word_range(value, dtype),
            ScalarOperand::Scalar(_) => false,
        });
        if !operands_in_range { return (self.arena.scalar_integer(operation, &reached), true); }
        let candidate = match (operation, words.as_deref()) {
            (ScalarOp::Math(MathOp::Min), Some([a, b])) => Some(self.arena.int_min(*a, *b)),
            (ScalarOp::Math(MathOp::Max), Some([a, b])) => Some(self.arena.int_max(*a, *b)),
            (ScalarOp::Binary(op @ (SourceBinary::Add | SourceBinary::Sub | SourceBinary::Mul)), Some([a, b])) => {
                // Candidate bounds do not mention this operation's result binding
                // or assume the typed result range: wrapping remains explicit.
                let value = match op {
                    SourceBinary::Add => self.arena.int_add(*a, *b),
                    SourceBinary::Sub => self.arena.int_sub(*a, *b),
                    _ => self.arena.int_mul(*a, *b),
                };
                self.word_range(value, dtype).then_some(value)
            }
            (ScalarOp::Unary(SourceUnary::Neg), Some([a])) => {
                let zero = self.arena.int(0);
                let value = self.arena.int_sub(zero, *a);
                self.word_range(value, dtype).then_some(value)
            }
            (ScalarOp::Math(MathOp::Abs), Some([a])) => {
                let zero = self.arena.int(0);
                let negative = self.arena.int_sub(zero, *a);
                let value = self.arena.int_max(*a, negative);
                self.word_range(value, dtype).then_some(value)
            }
            (ScalarOp::Binary(op @ (SourceBinary::Div | SourceBinary::Rem)), Some([a, b])) => {
                let one = self.arena.int(1);
                let positive = self.arena.int_sub(*b, one);
                if self.nonnegative(*a) && self.nonnegative(positive) {
                    Some(if op == SourceBinary::Div { self.arena.int_div(*a, *b) } else { self.arena.int_rem(*a, *b) })
                } else { None }
            }
            (ScalarOp::Cast(target), Some([a])) => {
                if self.word_range(*a, target) { Some(*a) }
                else {
                    // The wrap is ordinary remainder/selection arithmetic;
                    // reach it so an established source interval decides it.
                    let wrapped = self.arena.int_to_word(*a, target);
                    let (reached, defined) = self.value(wrapped);
                    Some(if defined { reached } else { wrapped })
                }
            }
            _ => None,
        };
        (candidate.unwrap_or_else(|| self.arena.scalar_integer(operation, &reached)), true)
    }

    /// The value of an integer ordering these facts establish either way.
    fn decided_comparison(&mut self, condition: BoolExpr) -> Option<bool> {
        let NodeView::Cmp {
            op,
            lhs: AnyExpr::Int(lhs),
            rhs: AnyExpr::Int(rhs),
        } = self.arena.view(AnyExpr::Bool(condition))
        else {
            return None;
        };
        let (lhs, lhs_defined) = self.value(lhs);
        let (rhs, rhs_defined) = self.value(rhs);
        if !(lhs_defined && rhs_defined) {
            return None;
        }
        let (when_true, when_false) = match op {
            CmpOp::Ge => ((rhs, lhs, false), (lhs, rhs, true)),
            CmpOp::Lt => ((lhs, rhs, true), (rhs, lhs, false)),
            CmpOp::Gt => ((rhs, lhs, true), (lhs, rhs, false)),
            CmpOp::Le => ((lhs, rhs, false), (rhs, lhs, true)),
            CmpOp::Eq | CmpOp::Ne => return None,
        };
        // `(a, b, strict)`: `a < b` when strict, `a <= b` otherwise.
        let mut holds = |(a, b, strict): (IntExpr, IntExpr, bool)| {
            let mut gap = self.arena.int_sub(b, a);
            if strict {
                let one = self.arena.int(1);
                gap = self.arena.int_sub(gap, one);
            }
            established_nonnegative(self.arena, self.facts, gap)
        };
        if holds(when_true) {
            Some(true)
        } else if holds(when_false) {
            Some(false)
        } else {
            None
        }
    }

    fn exact_zeros(&self, value: Poly) -> Poly {
        self.world.exact.apply(value)
    }

    fn value(&mut self, original: IntExpr) -> (IntExpr, bool) {
        if let Some(value) = self.world.memo.borrow().get(&original) {
            return *value;
        }
        let (node, defined) = match self.arena.view(AnyExpr::Int(original)) {
            NodeView::Symbol(symbol) if self.facts.definitions.contains_key(&symbol) => {
                let meaning = self.facts.definitions[&symbol];
                self.value(meaning)
            }
            NodeView::ScalarInteger { operation, operands } => {
                let operands = operands.to_vec();
                self.typed_value(original, operation, &operands)
            }
            NodeView::Binary {
                op,
                lhs: AnyExpr::Int(a),
                rhs: AnyExpr::Int(b),
            } if matches!(
                op,
                BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::Min
                    | BinaryOp::Max
                    | BinaryOp::Div
                    | BinaryOp::Rem
            ) =>
            {
                let (a, a_defined) = self.value(a);
                let (b, b_defined) = self.value(b);
                let divisor = constant(self.arena, b);
                let defined = a_defined
                    && b_defined
                    && (!matches!(op, BinaryOp::Div | BinaryOp::Rem)
                        || divisor.is_some_and(|d| d != 0));
                if !defined {
                    (original, false)
                } else {
                    let node = match op {
                        BinaryOp::Add => self.arena.int_add(a, b),
                        BinaryOp::Sub => self.arena.int_sub(a, b),
                        BinaryOp::Mul => self.arena.int_mul(a, b),
                        BinaryOp::Min | BinaryOp::Max => {
                            let left = normalize_int(self.arena, a);
                            let right = normalize_int(self.arena, b);
                            let left_first = established_polynomial_nonnegative(
                                self.arena,
                                self.facts,
                                right.sub(&left),
                            );
                            let right_first = !left_first
                                && established_polynomial_nonnegative(
                                    self.arena,
                                    self.facts,
                                    left.sub(&right),
                                );
                            match (op, left_first, right_first) {
                                (BinaryOp::Min, true, _) | (BinaryOp::Max, _, true) => a,
                                (BinaryOp::Min, _, true) | (BinaryOp::Max, true, _) => b,
                                (BinaryOp::Min, _, _) => self.arena.int_min(a, b),
                                _ => self.arena.int_max(a, b),
                            }
                        }
                        BinaryOp::Div if divisor.is_some_and(|d| d > 0) => self.arena.int_div(a, b),
                        BinaryOp::Rem if divisor.is_some_and(|d| d > 0) => {
                            let numerator = normalize_int(self.arena, a);
                            let upper = normalize_int(self.arena, b)
                                .sub(&Poly::constant(1))
                                .sub(&numerator);
                            let divisor = normalize_int(self.arena, b);
                            if established_polynomial_nonnegative(
                                self.arena,
                                self.facts,
                                numerator.clone(),
                            ) && established_polynomial_nonnegative(self.arena, self.facts, upper)
                            {
                                a
                            } else if established_polynomial_nonnegative(
                                self.arena,
                                self.facts,
                                numerator.add(&divisor),
                            ) && established_polynomial_nonnegative(
                                self.arena,
                                self.facts,
                                Poly::constant(-1).sub(&numerator),
                            ) {
                                // Euclidean remainder of `-d <= n < 0` is `n + d`.
                                self.arena.int_add(a, b)
                            } else {
                                self.arena.int_rem(a, b)
                            }
                        }
                        // Unknown/signed divisors retain the original operation;
                        // no unsigned interval rule is applied to their meaning.
                        _ => original,
                    };
                    (node, true)
                }
            }
            // A selection whose integer comparison these facts decide is the
            // chosen operand (for example a fixed-width wrap of an in-range
            // value is that value).
            NodeView::Select {
                cond,
                then: AnyExpr::Int(then),
                otherwise: AnyExpr::Int(otherwise),
            } => match self.decided_comparison(cond) {
                Some(true) => self.value(then),
                Some(false) => self.value(otherwise),
                None => (original, self.arena.is_total(AnyExpr::Int(original))),
            },
            _ => (original, self.arena.is_total(AnyExpr::Int(original))),
        };
        let value = if defined {
            let p = self.exact_zeros(normalize_int(self.arena, node));
            if p.valid {
                intern(self.arena, &p)
            } else {
                original
            }
        } else {
            original
        };
        let result = (value, defined);
        self.world.memo.borrow_mut().insert(original, result);
        result
    }
}

/// Recompose a checked logical mixed-radix address. Quotient/remainder
/// decomposition is lossless: `n % d = n - (n / d) * d`. This reuses the
/// ordinary exact polynomial owner, so coefficient overflow cannot establish
/// coverage. Callers supply checked integer addresses, whose divisors are
/// positive on their execution path.
pub(crate) fn recompose_address(arena: &mut ExprArena, e: IntExpr) -> IntExpr {
    let mut p = normalize_int(arena, e);
    for atom in p.atoms() {
        if let Atom::Rem(numerator, denominator) = &atom {
            let quotient = numerator.quot(denominator);
            p = p.subst(&atom, &numerator.sub(&quotient.mul(denominator)));
        }
    }
    if p.valid {
        intern(arena, &p)
    } else {
        e
    }
}

/// `e / d` when `d` is a nonzero constant or monomial that divides every term
/// of `e`, so the quotient is exact for every assignment.
pub(crate) fn divide_exact(arena: &mut ExprArena, e: IntExpr, d: IntExpr) -> Option<IntExpr> {
    let divisor = normalize_int(arena, d);
    if divisor.terms.len() != 1 {
        return None;
    }
    let p = normalize_int(arena, e).divide_exactly(&divisor)?;
    p.valid.then(|| intern(arena, &p))
}

/// If `e` is `c * symbol + rest` with `rest` free of `symbol`, `(c, rest)`.
pub(crate) fn linear_in(
    arena: &mut ExprArena,
    e: IntExpr,
    symbol: SymbolId,
) -> Option<(i64, IntExpr)> {
    let (c, rest) = normalize_int(arena, e).linear_in(&Atom::Symbol(symbol))?;
    Some((c, intern(arena, &rest)))
}

/// See [`Poly::linear_coefficient`].
pub(crate) fn linear_coefficient(
    arena: &mut ExprArena,
    e: IntExpr,
    symbol: SymbolId,
) -> Option<IntExpr> {
    let c = normalize_int(arena, e).linear_coefficient(symbol)?;
    Some(intern(arena, &c))
}

/// Simultaneous substitution of symbols, also inside quotients and remainders.
pub(crate) fn substitute(
    arena: &mut ExprArena,
    e: IntExpr,
    map: &dyn Fn(SymbolId) -> Option<IntExpr>,
) -> IntExpr {
    let p = normalize_int(arena, e);
    if !p.valid {
        return e;
    }
    let substituted = substitute_poly(arena, &p, map);
    if substituted.valid {
        intern(arena, &substituted)
    } else {
        e
    }
}

fn substitute_poly(arena: &ExprArena, p: &Poly, map: &dyn Fn(SymbolId) -> Option<IntExpr>) -> Poly {
    let mut out = Poly::constant(0);
    for (monomial, coefficient) in &p.terms {
        let mut term = Poly::constant(*coefficient);
        for (atom, power) in monomial {
            let factor = match atom {
                Atom::Symbol(s) => match map(*s) {
                    Some(value) => normalize_int(arena, value),
                    None => Poly::atom(atom.clone()),
                },
                Atom::Quot(n, d) => {
                    substitute_poly(arena, n, map).quot(&substitute_poly(arena, d, map))
                }
                Atom::Rem(n, d) => {
                    substitute_poly(arena, n, map).rem(&substitute_poly(arena, d, map))
                }
                Atom::Foreign(_) => Poly::atom(atom.clone()),
            };
            for _ in 0..*power {
                term = term.mul(&factor);
            }
        }
        out = out.add(&term);
    }
    out
}

/// Renders a node with symbol names, in normalized form.
pub(crate) fn display(arena: &ExprArena, e: IntExpr, name: &dyn Fn(SymbolId) -> String) -> String {
    format_poly(&normalize_int(arena, e), name)
}

fn format_atom(a: &Atom, name: &dyn Fn(SymbolId) -> String) -> String {
    match a {
        Atom::Symbol(s) => name(*s),
        Atom::Quot(n, d) => format!("({} / {})", grouped(n, name), grouped(d, name)),
        Atom::Rem(n, d) => format!("({} % {})", grouped(n, name), grouped(d, name)),
        Atom::Foreign(f) => format!("{:?}", f.node),
    }
}

fn grouped(s: &Poly, name: &dyn Fn(SymbolId) -> String) -> String {
    if s.terms.len() > 1 {
        format!("({})", format_poly(s, name))
    } else {
        format_poly(s, name)
    }
}

fn format_poly(p: &Poly, name: &dyn Fn(SymbolId) -> String) -> String {
    if p.terms.is_empty() {
        return "0".to_string();
    }
    let mut out = String::new();
    let mut first = true;
    for (m, c) in &p.terms {
        let sign = if *c < 0 { "-" } else { "+" };
        if !first || *c < 0 {
            if first {
                out.push('-');
            } else {
                out.push_str(&format!(" {sign} "));
            }
        }
        first = false;
        let mag = c.unsigned_abs();
        if m.is_empty() {
            out.push_str(&mag.to_string());
            continue;
        }
        if mag != 1 {
            out.push_str(&format!("{mag} * "));
        }
        let mut factors = Vec::new();
        for (a, k) in m {
            for _ in 0..*k {
                factors.push(format_atom(a, name));
            }
        }
        out.push_str(&factors.join(" * "));
    }
    out
}

// ---------------------------------------------------------------------------
// Facts
// ---------------------------------------------------------------------------

/// Known bounds on symbols, and equalities that hold. Signed symbols have no
/// implicit lower bound; nonnegative origins install an explicit bound.
#[derive(Clone, Debug, Default)]
pub(crate) struct Facts {
    /// symbol -> inclusive upper bound
    upper: BTreeMap<SymbolId, IntExpr>,
    /// symbol -> inclusive lower bound, when established by its origin
    lower: BTreeMap<SymbolId, IntExpr>,
    /// Further bounds from path conditions; every entry is valid on its own.
    extra_upper: Vec<(SymbolId, IntExpr)>,
    extra_lower: Vec<(SymbolId, IntExpr)>,
    /// Expressions known to be zero.
    zero: Vec<IntExpr>,
    /// A source occurrence's oriented exact definition. Equality views are
    /// derived from this record; no second mutable equation list owns it.
    definitions: BTreeMap<SymbolId, IntExpr>,
    /// Expressions known nonnegative that bound no unit-coefficient symbol
    /// (`H / KV >= 1`, `T*P*P*C >= 1`).
    assumed: Vec<IntExpr>,
    /// Expressions known to be nonzero (`where M != 0`).
    nonzero: Vec<IntExpr>,
    /// Whole boolean facts; a disjunction never grants either arm alone.
    boolean: Vec<BoolExpr>,
    /// The caches of every world with exactly these facts (`Facts::caches`).
    /// Unset until first use after a change.
    caches: RefCell<Option<Rc<WorldCaches>>>,
}

/// Results derived under one exact fact content. Every world with that
/// content shares them: each entry holds under those facts alone, whichever
/// world derived it, so reuse never grants an unestablished proposition.
#[derive(Debug, Default)]
struct WorldCaches {
    /// Proof results under exactly these facts (rule 7).
    memo: RefCell<HashMap<Poly, Memo>>,
    /// Exact reached scalar reductions, separated by arena identity.
    scalar_cache: RefCell<HashMap<IntExpr, ReachedScalarWorld>>,
    /// The exact premise index, prepared once per arena.
    prepared: RefCell<HashMap<ArenaId, PreparedFacts>>,
    /// The established interval premises, selected once per arena. Selection
    /// consults proved memo entries, so a newly proved goal discards it along
    /// with the reached scalar results.
    interval: RefCell<HashMap<ArenaId, Rc<IntervalPremises>>>,
    /// Whether the facts directly contradict each other.
    contradiction: RefCell<HashMap<ArenaId, bool>>,
    /// Comparison condition -> its value decided by these facts' established
    /// evidence, or `None` when undecided.
    comparisons: RefCell<HashMap<crate::initialization::Condition, Option<bool>>>,
}

/// A fast multiplicative hasher for fact-content keys. Equal keys are still
/// confirmed by full comparison, so the hash only selects a bucket.
#[derive(Default)]
struct ContentHasher(u64);
impl std::hash::Hasher for ContentHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.write_u64(u64::from(*byte));
        }
    }
    fn write_u8(&mut self, value: u8) {
        self.write_u64(u64::from(value));
    }
    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }
    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

thread_local! {
    /// Exact equation indexes, shared by every world of one arena with the
    /// same zero facts and definitions. Scoped to one arena on this thread and
    /// bounded like `WORLDS`.
    static EXACT: RefCell<(Option<crate::expr::ArenaId>, usize, HashMap<u64, Vec<(Facts, Rc<ExactZeros>)>>)> =
        RefCell::new((None, 0, HashMap::new()));
}

/// Fact contents seen on this thread, by content hash, with their caches.
/// Bounded: past the limit (or when an arena drops) the table is replaced so
/// dead-arena entries and backing buckets are released.
const WORLD_LIMIT: usize = 1024;
thread_local! {
    static WORLDS: RefCell<(usize, HashMap<u64, Vec<(Facts, Rc<WorldCaches>)>>)> =
        RefCell::default();
}

/// Releases thread-local prover caches when an [`ExprArena`] drops so
/// long-lived pool threads (e.g. Tokio blocking threads in `serve`) never
/// retain dead-arena `Facts`/`ExactZeros`/`WorldCaches` across compiles.
pub(crate) fn clear_thread_caches_for(arena: crate::expr::ArenaId) {
    let _ = EXACT.try_with(|exact| {
        if let Ok(mut guard) = exact.try_borrow_mut() {
            if guard.0 == Some(arena) {
                *guard = (None, 0, HashMap::new());
            }
        }
    });
    let _ = WORLDS.try_with(|worlds| {
        if let Ok(mut guard) = worlds.try_borrow_mut() {
            if guard.0 > 0 {
                *guard = Default::default();
            }
        }
    });
}

/// What is known about one subgoal at the fixed depths searched so far. The
/// search is monotone in its depth, so a success holds at every greater depth
/// and a failure at every smaller one.
#[derive(Clone, Copy, Debug)]
struct Memo {
    /// The least depth at which the goal was proved.
    proved: Option<usize>,
    /// The greatest depth at which the goal failed.
    failed: usize,
}

impl Facts {
    pub(crate) fn new() -> Facts {
        Facts::default()
    }

    /// Publish an immutable source version. A changed meaning or cycle rejects
    /// the internal publication invariant; owners must mint a new version.
    pub(crate) fn define_scalar(&mut self, arena: &ExprArena, binding: SymbolId, meaning: IntExpr) -> bool {
        if let Some(existing) = self.definitions.get(&binding) {
            return *existing == meaning;
        }
        let mut pending = symbols(arena, meaning);
        let mut seen = HashSet::new();
        while let Some(symbol) = pending.pop() {
            if symbol == binding { return matches!(arena.view(meaning.into()), NodeView::Symbol(symbol) if symbol == binding); }
            if seen.insert(symbol) {
                if let Some(definition) = self.definitions.get(&symbol) {
                    pending.extend(symbols(arena, *definition));
                }
            }
        }
        self.changed().definitions.insert(binding, meaning);
        true
    }

    fn scalar_defined(&self, arena: &ExprArena, value: IntExpr) -> bool {
        if arena.is_total(value.into()) {
            return true;
        }
        // Successful exits can carry this premise inside a disjunction of
        // conjunctive paths. Reuse the Boolean implication owner: one unknown
        // alternative must never establish another alternative's continuation.
        let mut pending = self.boolean.clone();
        let mut seen = HashSet::new();
        while let Some(predicate) = pending.pop() {
            if !seen.insert(predicate) {
                continue;
            }
            if matches!(arena.view(predicate.into()),
                NodeView::Unary { op: crate::expr::UnaryOp::ScalarIntegerDefined, operand: AnyExpr::Int(operand) } if operand == value)
                && self.boolean.iter().any(|known| Self::boolean_implies(arena, *known, predicate))
            {
                return true;
            }
            if let Some((_, operands)) = Self::boolean_operands(arena, predicate) {
                pending.extend(operands);
            }
        }
        false
    }

    /// Premise of this source continuation, not a global totality assertion.
    pub(crate) fn assume_scalar_defined(&mut self, arena: &mut ExprArena, value: IntExpr) {
        if matches!(arena.view(value.into()), NodeView::ScalarInteger { .. }) {
            let defined = arena.scalar_integer_defined(value);
            self.assume_boolean(defined);
        }
    }

    pub(crate) fn assume_boolean(&mut self, value: BoolExpr) {
        if !self.boolean.contains(&value) {
            self.changed().boolean.push(value);
        }
    }

    /// Structural implication of whole boolean domains, without selecting an
    /// unknown disjunct. In particular a smaller allowed set implies a larger
    /// one, while an allowed set never implies one of its individual members.
    fn boolean_operands(arena: &ExprArena, value: BoolExpr) -> Option<(NaryOp, Vec<BoolExpr>)> {
        let (op, values) = match arena.view(value.into()) {
            NodeView::Binary {
                op,
                lhs: AnyExpr::Bool(lhs),
                rhs: AnyExpr::Bool(rhs),
            } if matches!(op, BinaryOp::And | BinaryOp::Or) => (
                if op == BinaryOp::And {
                    NaryOp::All
                } else {
                    NaryOp::Any
                },
                vec![lhs, rhs],
            ),
            NodeView::Nary { op, operands } if matches!(op, NaryOp::All | NaryOp::Any) => {
                let values = operands
                    .iter()
                    .map(|value| match value {
                        AnyExpr::Bool(value) => Some(*value),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()?;
                (op, values)
            }
            _ => return None,
        };
        let mut flattened = Vec::new();
        for value in values {
            match Self::boolean_operands(arena, value) {
                Some((child_op, children)) if child_op == op => flattened.extend(children),
                _ => flattened.push(value),
            }
        }
        Some((op, flattened))
    }

    fn boolean_implies(arena: &ExprArena, known: BoolExpr, required: BoolExpr) -> bool {
        if known == required {
            return true;
        }
        if let Some((NaryOp::Any, operands)) = Self::boolean_operands(arena, known) {
            return operands
                .iter()
                .all(|value| Self::boolean_implies(arena, *value, required));
        }
        if let Some((NaryOp::All, operands)) = Self::boolean_operands(arena, required) {
            return operands
                .iter()
                .all(|value| Self::boolean_implies(arena, known, *value));
        }
        if let Some((NaryOp::All, operands)) = Self::boolean_operands(arena, known) {
            return operands
                .iter()
                .any(|value| Self::boolean_implies(arena, *value, required));
        }
        if let Some((NaryOp::Any, operands)) = Self::boolean_operands(arena, required) {
            return operands
                .iter()
                .any(|value| Self::boolean_implies(arena, known, *value));
        }
        false
    }

    /// Integer equalities to every point of a finite contiguous interval are
    /// exhaustive when the existing numeric facts bound the same quantity.
    /// A gap in the allowed values is never filled by interval reasoning.
    fn equality_interval(&self, arena: &mut ExprArena, value: BoolExpr) -> bool {
        fn collect(arena: &ExprArena, value: BoolExpr, out: &mut Vec<(IntExpr, i64)>) -> bool {
            if let Some((NaryOp::Any, values)) = Facts::boolean_operands(arena, value) {
                return values.into_iter().all(|value| collect(arena, value, out));
            }
            let NodeView::Cmp {
                op: CmpOp::Eq,
                lhs: AnyExpr::Int(lhs),
                rhs: AnyExpr::Int(rhs),
            } = arena.view(value.into())
            else {
                return false;
            };
            if let Some(value) = constant(arena, rhs) {
                out.push((lhs, value));
                true
            } else if let Some(value) = constant(arena, lhs) {
                out.push((rhs, value));
                true
            } else {
                false
            }
        }
        let mut alternatives = Vec::new();
        if !collect(arena, value, &mut alternatives) {
            return false;
        }
        let Some((expression, _)) = alternatives.first().copied() else {
            return false;
        };
        if alternatives
            .iter()
            .any(|(candidate, _)| *candidate != expression)
        {
            return false;
        }
        let mut allowed = alternatives
            .into_iter()
            .map(|(_, value)| value)
            .collect::<Vec<_>>();
        allowed.sort_unstable();
        allowed.dedup();
        let minimum = allowed[0];
        let maximum = *allowed.last().unwrap();
        if i128::from(maximum) - i128::from(minimum) != (allowed.len() - 1) as i128 {
            return false;
        }
        let lower = arena.int(minimum);
        let upper = arena.int(maximum);
        derive_le(arena, self, lower, expression).is_established() && derive_le(arena, self, expression, upper).is_established()
    }

    fn boolean_false(&self, arena: &mut ExprArena, value: BoolExpr) -> bool {
        if let Some((op, values)) = Self::boolean_operands(arena, value) {
            return match op {
                NaryOp::All => values.iter().any(|value| self.boolean_false(arena, *value)),
                NaryOp::Any => values.iter().all(|value| self.boolean_false(arena, *value)),
                _ => unreachable!("boolean operands contain only conjunction/disjunction"),
            };
        }
        match arena.view(value.into()) {
            NodeView::BoolConst(value) => !value,
            NodeView::Cmp {
                op,
                lhs: AnyExpr::Int(lhs),
                rhs: AnyExpr::Int(rhs),
            } => {
                let op = match op {
                    CmpOp::Eq => CmpOp::Ne,
                    CmpOp::Ne => CmpOp::Eq,
                    CmpOp::Ge => CmpOp::Lt,
                    CmpOp::Gt => CmpOp::Le,
                    CmpOp::Le => CmpOp::Gt,
                    CmpOp::Lt => CmpOp::Ge,
                };
                let opposite = arena.int_cmp(op, lhs, rhs);
                self.boolean(arena, opposite)
            }

            _ => false,
        }
    }

    /// Derive numeric facts only from an established whole domain. A
    /// disjunction contributes its remaining arm only after every other arm
    /// has been proved false from the reached branch's existing facts.
    pub(crate) fn refine_booleans(&mut self, arena: &mut ExprArena) {
        fn refine(
            facts: &mut Facts,
            arena: &mut ExprArena,
            value: BoolExpr,
            derived: &mut std::collections::HashSet<BoolExpr>,
        ) -> bool {
            if let Some((op, values)) = Facts::boolean_operands(arena, value) {
                return match op {
                    NaryOp::All => {
                        let mut changed = false;
                        for value in values {
                            changed |= refine(facts, arena, value, derived);
                        }
                        changed
                    }
                    NaryOp::Any => {
                        let total = values.len();
                        let surviving = values
                            .into_iter()
                            .filter(|value| !facts.boolean_false(arena, *value))
                            .collect::<Vec<_>>();
                        if let [value] = surviving.as_slice() {
                            refine(facts, arena, *value, derived)
                        } else if !surviving.is_empty() && surviving.len() < total {
                            // Keep the remaining whole domain, never select
                            // an unknown alternative. Excluding F=0 from
                            // {0,1,2} establishes {1,2}, not either member.
                            let remaining = arena.any(&surviving);
                            if derived.insert(remaining) {
                                facts.assume_boolean(remaining);
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    _ => unreachable!("boolean operands contain only conjunction/disjunction"),
                };
            }
            match arena.view(value.into()) {
                NodeView::Cmp {
                    op,
                    lhs: AnyExpr::Int(lhs),
                    rhs: AnyExpr::Int(rhs),
                } => {
                    if !derived.insert(value) {
                        return false;
                    }
                    let delta = arena.int_sub(lhs, rhs);
                    match op {
                        CmpOp::Eq => facts.assume_zero(arena, delta),
                        CmpOp::Ne => facts.assume_nonzero(arena, delta),
                        CmpOp::Ge => facts.assume_nonnegative(arena, delta),
                        CmpOp::Le => {
                            let reverse = arena.int_sub(rhs, lhs);
                            facts.assume_nonnegative(arena, reverse);
                        }
                        CmpOp::Gt | CmpOp::Lt => {
                            let delta = if op == CmpOp::Lt {
                                arena.int_sub(rhs, lhs)
                            } else {
                                delta
                            };
                            let one = arena.int(1);
                            let strict = arena.int_sub(delta, one);
                            facts.assume_nonnegative(arena, strict);
                        }
                    }
                    true
                }
                _ => false,
            }
        }
        let known = self.boolean.clone();
        let mut derived = std::collections::HashSet::new();
        loop {
            let mut changed = false;
            for value in &known {
                changed |= refine(self, arena, *value, &mut derived);
            }
            if !changed {
                break;
            }
        }
    }

    pub(crate) fn boolean(&self, arena: &mut ExprArena, value: BoolExpr) -> bool {
        let known = arena.all(&self.boolean);
        if arena.entails(known, value)
            || self
                .boolean
                .iter()
                .any(|known| Self::boolean_implies(arena, *known, value))
        {
            return true;
        }
        if let Some((op, values)) = Self::boolean_operands(arena, value) {
            if op == NaryOp::Any
                && (self.equality_interval(arena, value) || finite_case_boolean(arena, self, value))
            {
                return true;
            }
            return match op {
                NaryOp::All => values.iter().all(|value| self.boolean(arena, *value)),
                NaryOp::Any => values.iter().any(|value| self.boolean(arena, *value)),
                _ => unreachable!("boolean operands contain only conjunction/disjunction"),
            };
        }
        match arena.view(AnyExpr::Bool(value)) {
            NodeView::BoolConst(value) => value,

            NodeView::Cmp {
                op,
                lhs: AnyExpr::Int(lhs),
                rhs: AnyExpr::Int(rhs),
            } => match op {
                CmpOp::Ge => {
                    let delta = arena.int_sub(lhs, rhs);
                    nonneg(arena, self, delta)
                }
                CmpOp::Gt => derive_lt(arena, self, rhs, lhs).is_established(),
                CmpOp::Le => derive_le(arena, self, lhs, rhs).is_established(),
                CmpOp::Lt => derive_lt(arena, self, lhs, rhs).is_established(),
                CmpOp::Eq => {
                    let delta = arena.int_sub(lhs, rhs);
                    zero(arena, self, delta)
                }
                CmpOp::Ne => {
                    let delta = arena.int_sub(lhs, rhs);
                    self.nonzero(arena, delta)
                }
            },
            _ => false,
        }
    }

    /// Every change to the facts invalidates the proofs made under them.
    fn changed(&mut self) -> &mut Self {
        *self.caches.get_mut() = None;
        self
    }

    /// The shared caches of this exact fact content.
    fn caches(&self) -> Rc<WorldCaches> {
        if let Some(caches) = &*self.caches.borrow() {
            return caches.clone();
        }
        let key = {
            use std::hash::{Hash, Hasher};
            let mut hasher = ContentHasher::default();
            self.upper.hash(&mut hasher);
            self.lower.hash(&mut hasher);
            self.extra_upper.hash(&mut hasher);
            self.extra_lower.hash(&mut hasher);
            self.zero.hash(&mut hasher);
            self.definitions.hash(&mut hasher);
            self.assumed.hash(&mut hasher);
            self.nonzero.hash(&mut hasher);
            self.boolean.hash(&mut hasher);
            hasher.finish()
        };
        let caches = WORLDS.with(|worlds| {
            let mut worlds = worlds.borrow_mut();
            if worlds.0 >= WORLD_LIMIT {
                *worlds = Default::default();
            }
            if let Some((_, caches)) = worlds
                .1
                .get(&key)
                .and_then(|bucket| bucket.iter().find(|(known, _)| known.same_content(self)))
            {
                return caches.clone();
            }
            let caches = Rc::new(WorldCaches::default());
            let content = Facts {
                caches: RefCell::new(None),
                ..self.clone()
            };
            worlds.0 += 1;
            worlds.1.entry(key).or_default().push((content, caches.clone()));
            caches
        });
        *self.caches.borrow_mut() = Some(caches.clone());
        caches
    }

    /// The exact equation index of these zero facts and definitions.
    fn exact_zeros(&self, arena: &ExprArena) -> Rc<ExactZeros> {
        let key = {
            use std::hash::{Hash, Hasher};
            let mut hasher = ContentHasher::default();
            arena.identity().hash(&mut hasher);
            self.zero.hash(&mut hasher);
            self.definitions.hash(&mut hasher);
            hasher.finish()
        };
        let id = arena.identity();
        let known = EXACT.with(|exact| {
            let exact = exact.borrow();
            if exact.0 != Some(id) {
                return None;
            }
            exact.2.get(&key).and_then(|bucket| {
                bucket
                    .iter()
                    .find(|(facts, exact)| {
                        exact.arena == id
                            && facts.zero == self.zero
                            && facts.definitions == self.definitions
                    })
                    .map(|(_, exact)| exact.clone())
            })
        });
        if let Some(known) = known {
            return known;
        }
        let made = Rc::new(ExactZeros::new(id, self.zeros(arena)));
        EXACT.with(|exact| {
            let mut exact = exact.borrow_mut();
            if exact.0 != Some(id) || exact.1 >= WORLD_LIMIT {
                *exact = (Some(id), 0, HashMap::new());
            }
            exact.1 += 1;
            let content = Facts {
                zero: self.zero.clone(),
                definitions: self.definitions.clone(),
                ..Facts::default()
            };
            exact.2.entry(key).or_default().push((content, made.clone()));
        });
        made
    }

    /// A comparison's value already decided under these facts.
    pub(crate) fn comparison(
        &self,
        condition: &crate::initialization::Condition,
    ) -> Option<Option<bool>> {
        self.caches().comparisons.borrow().get(condition).copied()
    }

    pub(crate) fn remember_comparison(
        &self,
        condition: crate::initialization::Condition,
        value: Option<bool>,
    ) {
        self.caches()
            .comparisons
            .borrow_mut()
            .insert(condition, value);
    }

    fn same_content(&self, other: &Facts) -> bool {
        self.upper == other.upper
            && self.lower == other.lower
            && self.extra_upper == other.extra_upper
            && self.extra_lower == other.extra_lower
            && self.zero == other.zero
            && self.definitions == other.definitions
            && self.assumed == other.assumed
            && self.nonzero == other.nonzero
            && self.boolean == other.boolean
    }

    /// Newly established signs can select an exact min/max operand or reduce
    /// a remainder, or a stronger interval endpoint. Keep immutable equality
    /// metadata, but revisit DAG results and endpoint selection.
    fn learned_sign(&self) {
        let caches = self.caches();
        for world in caches.scalar_cache.borrow().values() {
            world.memo.borrow_mut().clear();
        }
        caches.interval.borrow_mut().clear();
    }

    /// Replace the lower endpoint owned by a binding or a newly entered world.
    /// Independently conjoined premises remain valid in that world.
    pub(crate) fn set_range_lower(&mut self, symbol: SymbolId, lo: IntExpr) {
        if self.lower.get(&symbol) != Some(&lo) {
            self.changed().lower.insert(symbol, lo);
        }
    }

    /// Install the range owned by a binding or quantified scope. This is a
    /// deliberate replacement, unlike adding a path or type premise.
    pub(crate) fn set_range(&mut self, symbol: SymbolId, lo: IntExpr, hi: IntExpr) {
        if self.lower.get(&symbol) != Some(&lo) || self.upper.get(&symbol) != Some(&hi) {
            let facts = self.changed();
            facts.lower.insert(symbol, lo);
            facts.upper.insert(symbol, hi);
        }
    }

    pub(crate) fn assume_zero(&mut self, arena: &ExprArena, e: IntExpr) {
        if !is_zero(arena, e) && !self.zero.contains(&e) {
            self.changed().zero.push(e);
        }
    }

    /// Assume `e != 0`.
    pub(crate) fn assume_nonzero(&mut self, arena: &ExprArena, e: IntExpr) {
        if constant(arena, e).is_none() && !self.nonzero.contains(&e) {
            self.changed().nonzero.push(e);
        }
    }

    /// Whether `e != 0` holds: `e` is at least one or at most minus one, or
    /// it is an assumed nonzero expression up to sign.
    pub(crate) fn nonzero(&self, arena: &mut ExprArena, e: IntExpr) -> bool {
        let one = arena.int(1);
        let positive = arena.int_sub(e, one);
        let zero = arena.int(0);
        let negated = arena.int_sub(zero, e);
        let negative = arena.int_sub(negated, one);
        if nonneg(arena, self, positive) || nonneg(arena, self, negative) {
            return true;
        }
        let value = normalize_int(arena, e);
        value.valid
            && self.nonzero.iter().any(|assumed| {
                let assumed = normalize_int(arena, *assumed);
                assumed == value || assumed == value.neg()
            })
    }

    /// A path condition `symbol <= hi`.
    pub(crate) fn add_upper(&mut self, symbol: SymbolId, hi: IntExpr) {
        if !self.extra_upper.contains(&(symbol, hi)) {
            self.changed().extra_upper.push((symbol, hi));
        }
    }

    /// A path condition `symbol >= lo`.
    pub(crate) fn add_lower(&mut self, symbol: SymbolId, lo: IntExpr) {
        if !self.extra_lower.contains(&(symbol, lo)) {
            self.changed().extra_lower.push((symbol, lo));
        }
    }

    /// Conjoin the bounds of a value of type `ty` held by `symbol` (L32 (a)):
    /// `index[B]` is `0 <= v <= B - 1`, an `i32` word is its two's-complement
    /// range and an unsigned word `0 <= v <= 2^bits - 1`. Every other type
    /// states nothing. Publishing a known value again does not replace the
    /// bounds already established by its source position. Missing primary
    /// endpoints are seeded for fresh bindings; the type premises are retained
    /// separately so later deliberate range replacement cannot erase them.
    pub(crate) fn assume_type(&mut self, arena: &mut ExprArena, symbol: SymbolId, ty: &ValueType) {
        let (lo, hi) = match ty {
            ValueType::Index { bound } => {
                let one = arena.int(1);
                (arena.int(0), arena.int_sub(*bound, one))
            }
            ValueType::Scalar(dtype) => match word_bounds(arena, *dtype) {
                Some(bounds) => bounds,
                None => return,
            },
            _ => return,
        };
        let seed_lower = !self.lower.contains_key(&symbol);
        let seed_upper = !self.upper.contains_key(&symbol);
        let add_lower = !self.extra_lower.contains(&(symbol, lo));
        let add_upper = !self.extra_upper.contains(&(symbol, hi));
        if seed_lower || seed_upper || add_lower || add_upper {
            let facts = self.changed();
            if seed_lower {
                facts.lower.insert(symbol, lo);
            }
            if seed_upper {
                facts.upper.insert(symbol, hi);
            }
            if add_lower {
                facts.extra_lower.push((symbol, lo));
            }
            if add_upper {
                facts.extra_upper.push((symbol, hi));
            }
        }
    }

    /// All conjunctive bounds, omitting a currently equal primary/extra pair
    /// during consumption without discarding either premise's ownership.
    fn lower_bounds(&self) -> impl Iterator<Item = (SymbolId, IntExpr)> + '_ {
        self.lower
            .iter()
            .map(|(symbol, bound)| (*symbol, *bound))
            .chain(self.extra_lower.iter().copied().filter(|(symbol, bound)| {
                self.lower.get(symbol) != Some(bound)
            }))
    }

    fn upper_bounds(&self) -> impl Iterator<Item = (SymbolId, IntExpr)> + '_ {
        self.upper
            .iter()
            .map(|(symbol, bound)| (*symbol, *bound))
            .chain(self.extra_upper.iter().copied().filter(|(symbol, bound)| {
                self.upper.get(symbol) != Some(bound)
            }))
    }

    /// Optional common-bound strengthening for a joined integer. Candidate
    /// inequalities must be established in both arms; unknown candidates
    /// add no facts. Later required checks retain the complete prover.
    /// Candidates are both arm values, zero, and fact bounds of their symbols,
    /// restricted to expressions in scope after the join.
    pub(crate) fn join_bounds(
        &mut self,
        arena: &mut ExprArena,
        joined: SymbolId,
        arms: [(&Facts, IntExpr); 2],
        in_scope: &dyn Fn(SymbolId) -> bool,
    ) {
        let mut candidates = vec![arms[0].1, arms[1].1, arena.int(0)];
        for (facts, value) in arms {
            for symbol in symbols(arena, value) {
                candidates.extend(facts.lower.get(&symbol).copied());
                candidates.extend(facts.upper.get(&symbol).copied());
                for (bounded, bound) in facts.extra_lower.iter().chain(&facts.extra_upper) {
                    if *bounded == symbol {
                        candidates.push(*bound);
                    }
                }
            }
        }
        let mut distinct: Vec<IntExpr> = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            if symbols(arena, candidate)
                .into_iter()
                .all(|symbol| in_scope(symbol))
                && !distinct.iter().any(|kept| same(arena, *kept, candidate))
            {
                distinct.push(candidate);
            }
        }
        for candidate in distinct {
            if arms.iter().all(|(facts, value)| {
                let difference = arena.int_sub(*value, candidate);
                established_nonnegative(arena, facts, difference)
            }) {
                self.add_lower(joined, candidate);
            }
            if arms.iter().all(|(facts, value)| {
                let difference = arena.int_sub(candidate, *value);
                established_nonnegative(arena, facts, difference)
            }) {
                self.add_upper(joined, candidate);
            }
        }
    }

    /// Assume `e >= 0`: a bound on every symbol with a unit coefficient, and
    /// the whole expression when it bounds no such symbol.
    pub(crate) fn assume_nonnegative(&mut self, arena: &mut ExprArena, e: IntExpr) {
        // Normalize using facts that held before this new assumption. This
        // preserves the reached proposition while exposing exact modular
        // round trips to ordinary bound/guard ownership.
        let e = canonical_with_facts(arena, self, e);
        let mut bounded = false;
        for symbol in symbols(arena, e) {
            match linear_in(arena, e, symbol) {
                Some((1, rest)) => {
                    let zero = arena.int(0);
                    let lower = arena.int_sub(zero, rest);
                    self.add_lower(symbol, lower);
                    bounded = true;
                }
                Some((-1, rest)) => {
                    self.add_upper(symbol, rest);
                    bounded = true;
                }
                _ => {}
            }
        }
        if !bounded && constant(arena, e).is_none() && !self.assumed.contains(&e) {
            self.changed().assumed.push(e);
        }
    }

    fn uppers_of(&self, arena: &ExprArena, symbol: SymbolId) -> Vec<Poly> {
        self.upper
            .get(&symbol)
            .copied()
            .into_iter()
            .chain(self.extra_upper.iter().filter_map(|(bounded, bound)| {
                (*bounded == symbol && self.upper.get(&symbol) != Some(bound)).then_some(*bound)
            }))
            .map(|bound| normalize_int(arena, bound))
            .collect()
    }

    fn lowers_of(&self, arena: &ExprArena, symbol: SymbolId) -> Vec<Poly> {
        self.lower
            .get(&symbol)
            .copied()
            .into_iter()
            .chain(self.extra_lower.iter().filter_map(|(bounded, bound)| {
                (*bounded == symbol && self.lower.get(&symbol) != Some(bound)).then_some(*bound)
            }))
            .map(|bound| normalize_int(arena, bound))
            .filter(|bound| !bound.is_zero())
            .collect()
    }

    fn lower_poly(&self, arena: &ExprArena, symbol: SymbolId) -> Option<Poly> {
        self.lower.get(&symbol).map(|e| normalize_int(arena, *e))
    }

    fn upper_poly(&self, arena: &ExprArena, symbol: SymbolId) -> Option<Poly> {
        self.upper.get(&symbol).map(|e| normalize_int(arena, *e))
    }

    fn zeros(&self, arena: &ExprArena) -> Vec<Poly> {
        self.zero.iter().map(|e| normalize_int(arena, *e)).chain(
            self.definitions.iter().map(|(binding, meaning)| Poly::symbol(*binding).sub(&normalize_int(arena, *meaning)))
        ).collect()
    }

    fn assumed(&self, arena: &ExprArena) -> Vec<Poly> {
        self.assumed
            .iter()
            .map(|e| normalize_int(arena, *e))
            .filter(|p| p.valid && !p.is_zero())
            .collect()
    }
}

// ---------------------------------------------------------------------------
// The prover
// ---------------------------------------------------------------------------

/// The rewriting depth of one proof. It is part of the documented rule set:
/// `nonneg(e)` is the fixed-depth search below, a function of the facts and
/// `e` alone, whatever order its rules are explored in (rule 7). The search
/// includes exact packing bounds and is exponential in depth. Keep this
/// fixed limit rather than expanding it to admit one source obligation;
/// unresolved goals remain diagnostics, never assumed facts.
const DEPTH: usize = 8;

#[derive(Clone, Debug)]
struct PreparedFacts {
    exact: Rc<ExactZeros>,
    assumed: Rc<Vec<Poly>>,
    /// Structural signs decided from an empty cycle guard. They are a
    /// function of the unchanged facts alone, independent of proof memo.
    structural: Rc<RefCell<HashMap<Poly, bool>>>,
    atom_signs: Rc<RefCell<HashMap<Atom, bool>>>,
    /// Symbol -> its normalized upper or lower bounds, in fact order.
    uppers: Rc<RefCell<HashMap<SymbolId, Rc<Vec<Poly>>>>>,
    lowers: Rc<RefCell<HashMap<SymbolId, Rc<Vec<Poly>>>>>,
}
struct Engine<'a> {
    arena: &'a ExprArena,
    facts: &'a Facts,
    exact: Rc<ExactZeros>,
    zeros: Rc<Vec<Poly>>,
    assumed: Rc<Vec<Poly>>,
    prepared: PreparedFacts,
}

/// The direction in which an atom may be replaced by one of its bounds
/// without raising the value of the expression that contains it (rule 6).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Monotone {
    /// Every monomial `c * a * R` with `a` has `c > 0` and `R >= 0`.
    Lower,
    /// Every monomial `c * a * R` with `a` has `c < 0` and `R >= 0`.
    Upper,
}

/// An admission request establishes a proposition or leaves it unresolved.
/// Unresolved is not a proof of its negation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Derivation { Established, Unresolved }
impl Derivation {
    pub(crate) fn is_established(self) -> bool { self == Self::Established }
    fn from_established(value: bool) -> Self { if value { Self::Established } else { Self::Unresolved } }
}
pub(crate) fn derive_nonnegative(arena: &mut ExprArena, facts: &Facts, value: IntExpr) -> Derivation {
    Derivation::from_established(nonneg(arena, facts, value))
}
pub(crate) fn derive_zero(arena: &mut ExprArena, facts: &Facts, value: IntExpr) -> Derivation {
    Derivation::from_established(zero(arena, facts, value))
}

/// Prove `e >= 0` under the facts.
fn nonneg(arena: &mut ExprArena, facts: &Facts, e: IntExpr) -> bool {
    let reached = ReachedScalarNormalForm::for_obligation(arena, facts).value(e).0;
    if nonneg_reached(arena, facts, reached) {
        return true;
    }
    // Recorded bounds keep their source form. When reaching rewrote the goal
    // (for example a selected min operand), the source form can still meet
    // those bounds term for term.
    !same(arena, reached, e)
        && normalize_int(arena, e).valid
        && nonneg_reached(arena, facts, e)
}

fn nonneg_reached(arena: &mut ExprArena, facts: &Facts, e: IntExpr) -> bool {
    let p = normalize_int(arena, e);
    // A shallow existing proof must not wait behind a failing deep branch.
    // Failed ranges are memoized; the final depth remains the same rule set.
    if !p.valid {
        return false;
    }
    let known = facts.caches().memo.borrow().get(&p).copied();
    if known.is_some_and(|memo| memo.proved.is_some_and(|depth| depth <= 1)) {
        return true;
    }
    // Recursive-search failure does not include the independent finite-domain
    // alternative. Preserve that alternative even when every depth is cached;
    // only avoid constructing the engine that would return the same failure.
    let engine = if known.is_some_and(|memo| memo.failed >= DEPTH) {
        None
    } else {
        Some(Engine::new(arena, facts))
    };
    if engine
        .as_ref()
        .is_some_and(|engine| engine.nonneg_steps(p.clone(), 1))
    {
        return true;
    }
    // Mandatory admission consumes the same established relations as optional
    // projection before extending them with the bounded derivation strategy.
    // Keep constant, direct and cached successes above this interval summary.
    // A successfully evaluated opaque word recipe retains its declared result
    // range even when it cannot project to mathematical Int.
    if established_polynomial_nonnegative(arena, facts, p.clone()) {
        return true;
    }
    if finite_domain_nonnegative(arena, facts, e) {
        // The exhaustive result is established under exactly these facts.
        // Keep it in the same success memo as every other positive proof.
        let caches = facts.caches();
        let mut memo = caches.memo.borrow_mut();
        let learned = memo.get(&p).is_none_or(|known| known.proved.is_none());
        memo.insert(
            p,
            Memo {
                proved: Some(1),
                failed: 0,
            },
        );
        drop(memo);
        if learned {
            facts.learned_sign();
        }
        return true;
    }
    engine.is_some_and(|engine| (2..=DEPTH).any(|depth| engine.nonneg_steps(p.clone(), depth)))
}

/// Whether `facts` hold on no execution, by direct evidence only: a nonzero
/// constant in the span of the exact equations, a nonzero premise that the
/// equations make zero, a negative constant assumption, or a symbol whose
/// lower bound structurally exceeds one of its upper bounds. This never
/// searches a derivation; an undetected contradiction leaves the world
/// reachable, which is always sound.
pub(crate) fn directly_contradictory(arena: &ExprArena, facts: &Facts) -> bool {
    if let Some(known) = facts.caches().contradiction.borrow().get(&arena.identity()) {
        return *known;
    }
    let engine = Engine::new(arena, facts);
    let contradictory = engine.exact.spans(Poly::constant(1))
        || facts.nonzero.iter().any(|value| {
            let value = engine.apply_zero_facts(normalize_int(arena, *value));
            value.is_zero() || (value.valid && engine.exact.spans(value))
        })
        || engine
            .assumed
            .iter()
            .any(|assumed| assumed.as_constant().is_some_and(|constant| constant < 0))
        || {
            let mut uppers = HashMap::<SymbolId, Vec<IntExpr>>::new();
            for (symbol, upper) in facts.upper_bounds() {
                uppers.entry(symbol).or_default().push(upper);
            }
            facts.lower_bounds().any(|(symbol, lower)| {
                let Some(uppers) = uppers.get(&symbol) else {
                    return false;
                };
                let lower = normalize_int(arena, lower);
                uppers.iter().any(|upper| {
                    let gap = engine.apply_zero_facts(
                        lower
                            .sub(&normalize_int(arena, *upper))
                            .sub(&Poly::constant(1)),
                    );
                    gap.valid && engine.nonnegative_polynomial(&gap, &mut HashSet::new())
                })
            })
        };
    facts
        .caches()
        .contradiction
        .borrow_mut()
        .insert(arena.identity(), contradictory);
    contradictory
}

pub(crate) fn established_nonnegative(arena: &ExprArena, facts: &Facts, e: IntExpr) -> bool {
    established_polynomial_nonnegative(arena, facts, normalize_int(arena, e))
}

fn established_polynomial_nonnegative(arena: &ExprArena, facts: &Facts, raw: Poly) -> bool {
    let engine = Engine::new(arena, facts);
    let canonical = engine.apply_zero_facts(raw.clone());
    if !raw.valid || !canonical.valid {
        return false;
    }
    let caches = facts.caches();
    let memo = caches.memo.borrow();
    if [&raw, &canonical]
        .iter()
        .any(|p| memo.get(*p).is_some_and(|m| m.proved.is_some()))
    {
        return true;
    }
    drop(memo);
    let premises = IntervalPremises::new(&engine);
    if let Some(known) = premises.decided.borrow().get(&canonical) {
        return *known;
    }
    let decided = interval_nonnegative(arena, &engine, &premises, canonical.clone());
    premises.decided.borrow_mut().insert(canonical, decided);
    decided
}

/// The interval and established-premise rules of
/// `established_polynomial_nonnegative` for one zero-reduced goal.
fn interval_nonnegative(
    arena: &ExprArena,
    engine: &Engine,
    premises: &IntervalPremises,
    canonical: Poly,
) -> bool {
    let known = |p: Poly| premises.known(engine, p);
    let tight_engine = Engine::new(arena, &premises.tightened);
    let (lower, _) = tight_engine.interval_over(&canonical, &|_| true);
    let lower = tight_engine.apply_zero_facts(lower);
    if tight_engine.nonnegative_polynomial(&lower, &mut HashSet::new()) {
        return true;
    }
    if known(canonical.clone()) || known(lower.clone()) {
        return true;
    }
    // Positive constant scaling preserves a polynomial's sign. Remove only
    // the common integer coefficient factor from the goal or its already
    // established interval lower bound; do not search new substitutions.
    let primitive = |mut value: Poly| {
        let factor = value.terms.values().fold(0u64, |mut factor, coefficient| {
            let mut remainder = coefficient.unsigned_abs();
            while remainder != 0 {
                (factor, remainder) = (remainder, factor % remainder);
            }
            factor
        });
        if factor <= 1 {
            return None;
        }
        for coefficient in value.terms.values_mut() {
            *coefficient = (i128::from(*coefficient) / i128::from(factor)) as i64;
        }
        Some(value)
    };
    let factored_known = |value: Poly| {
        if primitive(value.clone()).is_some_and(&known) {
            return true;
        }
        let Some(first) = value.terms.keys().next() else {
            return false;
        };
        let mut common = first.clone();
        for monomial in value.terms.keys().skip(1) {
            common.retain(|atom, power| {
                *power = (*power).min(monomial.get(atom).copied().unwrap_or(0));
                *power > 0
            });
        }
        // A common nonnegative factor times an established nonnegative
        // residual is nonnegative. An unknown signed factor is never removed.
        common.retain(|atom, _| engine.nonnegative_atom(atom, &mut HashSet::new()));
        if common.is_empty() {
            return false;
        }
        let mut residual = value;
        residual.terms = residual
            .terms
            .into_iter()
            .map(|(mut monomial, coefficient)| {
                for (atom, power) in &common {
                    let remaining = monomial[atom] - power;
                    if remaining == 0 {
                        monomial.remove(atom);
                    } else {
                        monomial.insert(atom.clone(), remaining);
                    }
                }
                (monomial, coefficient)
            })
            .collect();
        known(residual.clone()) || primitive(residual).is_some_and(&known)
    };
    factored_known(canonical) || factored_known(lower)
}

/// The goal-independent premises of `established_polynomial_nonnegative`
/// under one fact world: every established bound, and the interval world
/// whose structural endpoints are the strongest established ones.
#[derive(Debug)]
struct IntervalPremises {
    established: Vec<Poly>,
    /// Whether each established bound is zero-inert (`Engine::inert`).
    inert: Vec<bool>,
    /// Whether every reached assumption is zero-inert.
    assumed_inert: bool,
    /// Monomial -> the inert bounds with a nonzero coefficient on it.
    bounds_with: HashMap<Monomial, Vec<usize>>,
    /// The bounds that are not inert.
    active_bounds: Vec<usize>,
    /// Monomial -> the inert bounds with a positive coefficient on it.
    positive_on: HashMap<Monomial, Vec<usize>>,
    /// The inert bounds without a positive coefficient.
    nonpositive_bounds: Vec<usize>,
    /// The inert bounds without a nonconstant monomial.
    constant_bounds: Vec<usize>,
    tightened: Facts,
    /// Zero-reduced goal -> its interval/established-premise verdict, which
    /// is a function of these same facts and proved memo entries.
    decided: RefCell<HashMap<Poly, bool>>,
}

impl IntervalPremises {
    /// The premises of `engine`'s fact world. They depend only on its facts
    /// and proved memo entries; `Facts::changed` and `Facts::learned_sign`
    /// discard the shared result whenever either can differ.
    fn new(engine: &Engine) -> Rc<IntervalPremises> {
        let (arena, facts) = (engine.arena, engine.facts);
        if let Some(existing) = facts.caches().interval.borrow().get(&arena.identity()) {
            return existing.clone();
        }
        // Each extra bound is already a path or type premise. Select a stronger endpoint
        // only with direct established evidence; this never searches a proof.
        // Unit-symbol bounds retain the original inequality just as an
        // irreducible assumption does, even when two valid bounds are unordered.
        let mut established = (*engine.assumed).clone();
        for (symbol, bound) in facts.lower_bounds() {
            established.push(Poly::symbol(symbol).sub(&normalize_int(arena, bound)));
        }
        for (symbol, bound) in facts.upper_bounds() {
            established.push(normalize_int(arena, bound).sub(&Poly::symbol(symbol)));
        }
        let inert = established
            .iter()
            .map(|bound| engine.inert(bound))
            .collect::<Vec<_>>();
        let mut bounds_with = HashMap::<Monomial, Vec<usize>>::new();
        let mut positive_on = HashMap::<Monomial, Vec<usize>>::new();
        let mut active_bounds = Vec::new();
        let mut nonpositive_bounds = Vec::new();
        let mut constant_bounds = Vec::new();
        for (index, bound) in established.iter().enumerate() {
            if !inert[index] {
                active_bounds.push(index);
                continue;
            }
            for (monomial, coefficient) in &bound.terms {
                if *coefficient != 0 {
                    bounds_with.entry(monomial.clone()).or_default().push(index);
                }
                if *coefficient > 0 {
                    positive_on.entry(monomial.clone()).or_default().push(index);
                }
            }
            if bound.terms.values().all(|coefficient| *coefficient <= 0) {
                nonpositive_bounds.push(index);
            }
            if bound
                .terms
                .iter()
                .all(|(monomial, coefficient)| monomial.is_empty() || *coefficient == 0)
            {
                constant_bounds.push(index);
            }
        }
        let mut premises = IntervalPremises {
            inert,
            assumed_inert: engine.assumed.iter().all(|assumed| engine.inert(assumed)),
            bounds_with,
            active_bounds,
            positive_on,
            nonpositive_bounds,
            constant_bounds,
            established,
            tightened: facts.clone(),
            decided: RefCell::default(),
        };
        // This private interval world changes structural bounds below. It must
        // not publish those reductions into the original world's shared caches.
        // Every extra bound is itself a premise, so each choice is sound; the
        // candidate replaces the current endpoint when it is directly at least
        // as strong, without consulting the other bounds.
        premises.tightened.changed();
        for (symbol, candidate) in &facts.extra_lower {
            if premises.tightened.lower.get(symbol) == Some(candidate) {
                continue;
            }
            let use_candidate = premises.tightened.lower.get(symbol).is_none_or(|current| {
                directly_known(
                    engine,
                    normalize_int(arena, *candidate).sub(&normalize_int(arena, *current)),
                )
            });
            if use_candidate {
                premises.tightened.lower.insert(*symbol, *candidate);
            }
        }
        for (symbol, candidate) in &facts.extra_upper {
            if premises.tightened.upper.get(symbol) == Some(candidate) {
                continue;
            }
            let use_candidate = premises.tightened.upper.get(symbol).is_none_or(|current| {
                directly_known(
                    engine,
                    normalize_int(arena, *current).sub(&normalize_int(arena, *candidate)),
                )
            });
            if use_candidate {
                premises.tightened.upper.insert(*symbol, *candidate);
            }
        }
        let premises = Rc::new(premises);
        facts
            .caches()
            .interval
            .borrow_mut()
            .insert(arena.identity(), premises.clone());
        premises
    }

    /// `p >= 0` by direct established evidence under `engine`'s facts.
    fn known(&self, engine: &Engine, p: Poly) -> bool {
        let p = engine.apply_zero_facts(p);
        p.valid
            && (engine.assumed.contains(&p)
                || engine.nonnegative_polynomial(&p, &mut HashSet::new())
                || self.discharged_by_bound(engine, &p)
                || engine
                    .facts
                    .caches()
                    .memo
                    .borrow()
                    .get(&p)
                    .is_some_and(|m| m.proved.is_some()))
    }

    /// Some established bound `b` makes `p - b` structurally nonnegative.
    fn discharged_by_bound(&self, engine: &Engine, p: &Poly) -> bool {
        let inert = self.assumed_inert && engine.inert(p);
        let structural = |index: usize| {
            let bound = &self.established[index];
            if inert && self.inert[index] {
                engine.inert_difference_nonnegative(p, bound)
            } else {
                engine.nonnegative_polynomial(
                    &engine.apply_zero_facts(p.sub(bound)),
                    &mut HashSet::new(),
                )
            }
        };
        match self.candidates(engine, p) {
            Some(candidates) => candidates.into_iter().any(structural),
            None => (0..self.established.len()).any(structural),
        }
    }

    /// The bounds that can discharge `p`, in bound order: every other
    /// bound provably cannot. For inert `p` and bound `b`, every coefficient
    /// of `p - b` is nonnegative over nonnegative atoms only if `b` matches
    /// `p` exactly on each monomial of `p` with an atom of unknown sign, has
    /// at most `p`'s coefficient on each negative monomial of `p`, and has
    /// positive coefficients only on monomials of `p`. The gap of `p - b` to
    /// an assumption `a` is constant only if `b` has exactly `p - a`'s
    /// coefficient on a monomial where they differ (or, when they differ on
    /// none, `b` is constant). `None` keeps every bound.
    fn candidates(&self, engine: &Engine, p: &Poly) -> Option<Vec<usize>> {
        if !self.assumed_inert
            || !engine.inert(p)
            || p.terms.values().any(|coefficient| *coefficient == 0)
        {
            return None;
        }
        let coefficient = |bound: usize, monomial: &Monomial| {
            self.established[bound]
                .terms
                .get(monomial)
                .copied()
                .unwrap_or(0)
        };
        let with = |monomial: &Monomial| {
            self.bounds_with
                .get(monomial)
                .map_or(&[][..], Vec::as_slice)
        };
        let mut candidates = self.active_bounds.clone();
        // Structural coefficients.
        let unsigned = p.terms.iter().find(|(monomial, _)| {
            !monomial
                .keys()
                .all(|atom| engine.nonnegative_atom(atom, &mut HashSet::new()))
        });
        let negative = p.terms.iter().find(|(_, c)| **c < 0);
        match (unsigned, negative) {
            (Some((monomial, value)), _) => candidates.extend(
                with(monomial)
                    .iter()
                    .filter(|bound| coefficient(**bound, monomial) == *value),
            ),
            (None, Some((monomial, value))) => candidates.extend(
                with(monomial)
                    .iter()
                    .filter(|bound| coefficient(**bound, monomial) <= *value),
            ),
            (None, None) => {
                candidates.extend_from_slice(&self.nonpositive_bounds);
                for (monomial, value) in &p.terms {
                    if let Some(bounds) = self.positive_on.get(monomial) {
                        candidates.extend(
                            bounds
                                .iter()
                                .filter(|bound| coefficient(**bound, monomial) <= *value),
                        );
                    }
                }
            }
        }
        // Constant assumption gaps.
        for assumed in engine.assumed.iter() {
            let differing = p
                .terms
                .keys()
                .chain(assumed.terms.keys())
                .find(|monomial| {
                    !monomial.is_empty()
                        && p.terms.get(*monomial).copied().unwrap_or(0)
                            != assumed.terms.get(*monomial).copied().unwrap_or(0)
                });
            match differing {
                Some(monomial) => {
                    let p_value = p.terms.get(monomial).copied().unwrap_or(0);
                    let a_value = assumed.terms.get(monomial).copied().unwrap_or(0);
                    match p_value.checked_sub(a_value) {
                        Some(required) => candidates.extend(
                            with(monomial)
                                .iter()
                                .filter(|bound| coefficient(**bound, monomial) == required),
                        ),
                        // Out-of-range coefficients keep every bound for this gap.
                        None => candidates.extend(with(monomial)),
                    }
                }
                None => candidates.extend_from_slice(&self.constant_bounds),
            }
        }
        candidates.sort_unstable();
        candidates.dedup();
        Some(candidates)
    }
}

/// `p >= 0` as a reached assumption or by its structural sign alone.
fn directly_known(engine: &Engine, p: Poly) -> bool {
    let p = engine.apply_zero_facts(p);
    p.valid
        && (engine.assumed.contains(&p) || engine.nonnegative_polynomial(&p, &mut HashSet::new()))
}

/// The terms of `left - right`, exactly as `Poly::sub` builds them from the
/// monomial-ordered terms of a polynomial with validity `valid`; `None` when
/// that difference is invalid.
fn coefficient_difference<'a>(
    valid: bool,
    left: impl Iterator<Item = (&'a Monomial, &'a i64)>,
    right: &'a Poly,
) -> Option<Vec<(&'a Monomial, i64)>> {
    if !valid || !right.valid {
        return None;
    }
    let mut out = Vec::with_capacity(left.size_hint().0 + right.terms.len());
    let mut left = left.peekable();
    let mut right = right.terms.iter().peekable();
    loop {
        let order = match (left.peek(), right.peek()) {
            (None, None) => return Some(out),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (Some((l, _)), Some((r, _))) => l.cmp(r),
        };
        match order {
            std::cmp::Ordering::Less => {
                let (monomial, coefficient) = left.next().expect("peeked left term");
                out.push((monomial, *coefficient));
            }
            std::cmp::Ordering::Greater => {
                let (monomial, coefficient) = right.next().expect("peeked right term");
                let negated = coefficient.checked_neg()?;
                if negated != 0 {
                    out.push((monomial, negated));
                }
            }
            std::cmp::Ordering::Equal => {
                let (monomial, kept) = left.next().expect("peeked left term");
                let (_, coefficient) = right.next().expect("peeked right term");
                let negated = coefficient.checked_neg()?;
                if negated == 0 {
                    out.push((monomial, *kept));
                    continue;
                }
                let sum = kept.checked_add(negated)?;
                if sum != 0 {
                    out.push((monomial, sum));
                }
            }
        }
    }
}

/// An already established or structural nonnegative fact, without searching
/// arithmetic alternatives. Optional inference can use this cheaper evidence;
/// required proof obligations still use the complete fixed-depth `nonneg`.
pub(crate) fn directly_nonnegative(arena: &ExprArena, facts: &Facts, e: IntExpr) -> bool {
    let engine = Engine::new(arena, facts);
    let p = engine.apply_zero_facts(normalize_int(arena, e));
    p.valid
        && (engine.assumed.contains(&p) || engine.nonnegative_polynomial(&p, &mut HashSet::new()))
}

/// Prove `e == 0` under the zero facts.
fn zero(arena: &mut ExprArena, facts: &Facts, e: IntExpr) -> bool {
    let reached = canonical_with_facts(arena, facts, e);
    let engine = Engine::new(arena, facts);
    let p = engine.apply_zero_facts(normalize_int(arena, reached));
    p.valid
        && (p.is_zero()
            || engine.zeros.contains(&p)
            || engine.zeros.contains(&p.neg())
            || engine.exact.spans(p))
}

/// The pivot rows that decide membership in the span of `equations`.
fn zero_span_basis(equations: &[Poly]) -> BTreeMap<Monomial, Poly> {
    let mut basis = BTreeMap::new();
    for equation in equations.iter().filter(|p| p.valid) {
        let row = reduce_by_zero_span_basis(equation.clone(), &basis);
        if !row.valid {
            continue;
        }
        if let Some((pivot, _)) = row.terms.last_key_value() {
            basis.insert(pivot.clone(), row);
        }
    }
    basis
}

/// Eliminate the basis pivots from `row` in descending pivot order. An
/// elimination changes only monomials below its pivot (each pivot is its
/// equation's greatest monomial), so visiting just the pivots `row` contains
/// performs exactly the eliminations of a scan over every pivot.
fn reduce_by_zero_span_basis(mut row: Poly, basis: &BTreeMap<Monomial, Poly>) -> Poly {
    let mut below: Option<Monomial> = None;
    loop {
        let next = match &below {
            None => row.terms.keys().rev().find(|m| basis.contains_key(*m)),
            Some(bound) => row
                .terms
                .range::<Monomial, _>(..bound)
                .rev()
                .map(|(m, _)| m)
                .find(|m| basis.contains_key(*m)),
        };
        let Some(pivot) = next.cloned() else {
            return row;
        };
        let equation = &basis[&pivot];
        let coefficient = row.terms[&pivot];
        let factor = equation.terms[&pivot];
        row = row
            .mul(&Poly::constant(factor))
            .sub(&equation.mul(&Poly::constant(coefficient)));
        if !row.valid {
            return row;
        }
        below = Some(pivot);
    }
}

fn in_zero_span(goal: Poly, basis: &BTreeMap<Monomial, Poly>) -> bool {
    let result = reduce_by_zero_span_basis(goal, basis);
    result.valid && result.is_zero()
}

/// `a <= b`
pub(crate) fn derive_le(arena: &mut ExprArena, facts: &Facts, a: IntExpr, b: IntExpr) -> Derivation {
    let d = arena.int_sub(b, a);
    derive_nonnegative(arena, facts, d)
}

/// `a < b`
pub(crate) fn derive_lt(arena: &mut ExprArena, facts: &Facts, a: IntExpr, b: IntExpr) -> Derivation {
    let d = arena.int_sub(b, a);
    let one = arena.int(1);
    let d = arena.int_sub(d, one);
    derive_nonnegative(arena, facts, d)
}

impl<'a> Engine<'a> {
    fn new(arena: &'a ExprArena, facts: &'a Facts) -> Engine<'a> {
        let existing = facts.caches().prepared.borrow().get(&arena.identity()).cloned();
        let prepared = existing.unwrap_or_else(|| {
            let exact = facts.exact_zeros(arena);
            let assumed = facts
                .assumed(arena)
                .into_iter()
                .map(|assumed| exact.apply(assumed))
                .collect();
            let prepared = PreparedFacts {
                exact,
                assumed: Rc::new(assumed),
                structural: Rc::default(),
                atom_signs: Rc::default(),
                uppers: Rc::default(),
                lowers: Rc::default(),
            };
            facts.caches().prepared.borrow_mut().insert(arena.identity(), prepared.clone());
            prepared
        });
        Engine {
            arena,
            facts,
            zeros: prepared.exact.zeros.clone(),
            exact: prepared.exact.clone(),
            assumed: prepared.assumed.clone(),
            prepared,
        }
    }

    fn uppers_of(&self, symbol: SymbolId) -> Rc<Vec<Poly>> {
        if let Some(known) = self.prepared.uppers.borrow().get(&symbol) {
            return known.clone();
        }
        let bounds = Rc::new(self.facts.uppers_of(self.arena, symbol));
        self.prepared.uppers.borrow_mut().insert(symbol, bounds.clone());
        bounds
    }

    fn lowers_of(&self, symbol: SymbolId) -> Rc<Vec<Poly>> {
        if let Some(known) = self.prepared.lowers.borrow().get(&symbol) {
            return known.clone();
        }
        let bounds = Rc::new(self.facts.lowers_of(self.arena, symbol));
        self.prepared.lowers.borrow_mut().insert(symbol, bounds.clone());
        bounds
    }

    /// Exact zero application leaves every polynomial over `p`'s atoms
    /// unchanged: none is a zero atom, a reducible quotient or a remainder
    /// established zero.
    fn inert(&self, p: &Poly) -> bool {
        p.terms
            .keys()
            .all(|monomial| monomial.keys().all(|atom| !self.exact.active(atom)))
    }

    /// `nonnegative_polynomial(apply_zero_facts(p - a))` from an empty cycle
    /// guard, for inert `p`, `a` and reached assumptions. Zero application
    /// is then the identity on the difference and on its assumption gaps, so
    /// both structural rules are decided on its coefficients directly.
    fn inert_difference_nonnegative(&self, p: &Poly, a: &Poly) -> bool {
        let Some(difference) = coefficient_difference(p.valid, p.terms.iter(), a) else {
            return false;
        };
        self.assumed.iter().any(|assumed| {
            coefficient_difference(true, difference.iter().map(|(m, c)| (*m, c)), assumed)
                .is_some_and(|gap| match gap.as_slice() {
                    [] => true,
                    [(monomial, constant)] => monomial.is_empty() && *constant >= 0,
                    _ => false,
                })
        }) || difference.iter().all(|(monomial, coefficient)| {
            *coefficient >= 0
                && monomial
                    .keys()
                    .all(|atom| self.nonnegative_atom(atom, &mut HashSet::new()))
        })
    }

    /// The memoized search: each subgoal is decided once per depth range
    /// under these facts.
    fn nonneg_steps(&self, e: Poly, depth: usize) -> bool {
        if !e.valid || depth == 0 {
            return false;
        }
        if let Some(memo) = self.facts.caches().memo.borrow().get(&e) {
            if memo.proved.is_some_and(|proved| proved <= depth) {
                return true;
            }
            if depth <= memo.failed {
                return false;
            }
        }
        let proved = self.nonneg_rules(e.clone(), depth);
        let caches = self.facts.caches();
        let mut memo = caches.memo.borrow_mut();
        let known = memo.entry(e).or_insert(Memo {
            proved: None,
            failed: 0,
        });
        let learned = proved && known.proved.is_none();
        if proved {
            known.proved = Some(known.proved.map_or(depth, |least| least.min(depth)));
        } else {
            known.failed = known.failed.max(depth);
        }
        drop(memo);
        if learned {
            self.facts.learned_sign();
        }
        proved
    }

    fn nonneg_rules(&self, mut e: Poly, depth: usize) -> bool {
        e = self.apply_zero_facts(e);

        // A reached assumption already establishes this exact proposition.
        // Consult it before speculative arithmetic rewrites; the final rule
        // below would rediscover the same fact through `e - assumed == 0`.
        if self.assumed.contains(&e) {
            return true;
        }
        // Try existing direct proofs before any recursive alternative. The
        // assumption subtraction below is the same rule used at the end;
        // its structural subgoal needs one less depth, exactly as before.
        if self.nonnegative_polynomial(&e, &mut HashSet::new()) {
            return true;
        }
        if depth > 1
            && self.assumed.iter().any(|assumed| {
                self.nonnegative_polynomial(
                    &self.apply_zero_facts(e.sub(assumed)),
                    &mut HashSet::new(),
                )
            })
        {
            return true;
        }
        // Composite zero consequences are useful for remaining required
        // obligations, after the inexpensive existing positive rules.
        if self.exact.spans(e.clone()) {
            return true;
        }
        if depth > 0 {
            for atom in e.atoms() {
                let Atom::Quot(n, d) = &atom else {
                    continue;
                };
                if !established_polynomial_nonnegative(
                    self.arena,
                    self.facts,
                    d.sub(&Poly::constant(1)),
                ) {
                    continue;
                }
                let mut coefficient = Poly::default();
                let mut rest = Poly::default();
                let mut linear = true;
                for (monomial, value) in &e.terms {
                    let mut monomial = monomial.clone();
                    match monomial.remove(&atom) {
                        None => rest.insert(monomial, *value),
                        Some(1) => coefficient.insert(monomial, *value),
                        Some(_) => {
                            linear = false;
                            break;
                        }
                    }
                }
                let expected = Poly::constant(1).sub(d);
                let same = self.apply_zero_facts(coefficient.sub(&expected));
                if linear
                    && established_polynomial_nonnegative(
                        self.arena,
                        self.facts,
                        n.sub(&Poly::constant(1)),
                    )
                    && same.valid
                    && (same.is_zero() || self.exact.spans(same))
                    && self.nonneg_steps(rest.sub(&n.sub(&Poly::constant(1))), depth - 1)
                {
                    return true;
                }
            }
        }
        // Bound an atom by its upper bound where it only ever lowers the
        // value, or by a nonzero lower bound where it only raises it.
        let mut substitutions = Vec::new();
        for atom in e.atoms() {
            let Some(direction) = self.monotone(&e, &atom) else {
                continue;
            };
            let bounds: Vec<Poly> = match direction {
                Monotone::Upper => match &atom {
                    Atom::Rem(_, d) if self.positive_denominator_on_defined_atom(d) => {
                        vec![d.sub(&Poly::constant(1))]
                    }
                    Atom::Symbol(s) => (*self.uppers_of(*s)).clone(),
                    Atom::Foreign(f) => match self.arena.view(f.node) {
                        NodeView::Binary {
                            op: BinaryOp::Min,
                            lhs: AnyExpr::Int(lhs),
                            rhs: AnyExpr::Int(rhs),
                        } => vec![
                            normalize_int(self.arena, lhs),
                            normalize_int(self.arena, rhs),
                        ],
                        _ => Vec::new(),
                    },
                    Atom::Rem(..) | Atom::Quot(..) => Vec::new(),
                },
                Monotone::Lower => match &atom {
                    Atom::Symbol(s) => (*self.lowers_of(*s)).clone(),
                    Atom::Foreign(f) => match self.arena.view(f.node) {
                        NodeView::Binary {
                            op: BinaryOp::Max,
                            lhs: AnyExpr::Int(lhs),
                            rhs: AnyExpr::Int(rhs),
                        } => vec![
                            normalize_int(self.arena, lhs),
                            normalize_int(self.arena, rhs),
                        ],
                        _ => Vec::new(),
                    },
                    _ => Vec::new(),
                },
            };
            for b in bounds {
                let substituted = e.subst(&atom, &b);
                if substituted != e {
                    substitutions.push(substituted);
                }
            }
        }
        // Try every immediate bound before recursively combining bounds.
        if substitutions.iter().any(|s| {
            self.nonnegative_polynomial(&self.apply_zero_facts(s.clone()), &mut HashSet::new())
        }) {
            return true;
        }
        // For positive d,k and integer r, r-k*floor(n/d)>=0 iff
        // n <= d*(floor(r/k)+1)-1. Both quotients are Euclidean;
        // checked fixed-word division reaches this fragment only for
        // nonnegative numerators and positive denominators.
        for atom in e.atoms() {
            let Atom::Quot(n, d) = &atom else {
                continue;
            };
            let Some((coefficient, rest)) = e.linear_in(&atom) else {
                continue;
            };
            let Some(scale) = coefficient.checked_neg().filter(|value| *value > 0) else {
                continue;
            };
            // Introduce at most one floor over a quotient-free polynomial.
            // Reapplying this rewrite to residual quotient atoms would grow
            // nested floors without a decreasing symbolic measure.
            if d.as_constant().is_none_or(|divisor| divisor <= 0)
                || rest
                    .atoms()
                    .iter()
                    .any(|atom| !matches!(atom, Atom::Symbol(_)))
            {
                continue;
            }
            // Remove the known constant residue before introducing a floor.
            // If the remaining polynomial is an established multiple of k,
            // floor((multiple + residue)/k) is exactly multiple/k, including
            // a negative constant offset such as C-1 with even C.
            let residue = rest.constant_term().rem_euclid(scale);
            let aligned = rest.sub(&Poly::constant(residue));
            let scale = Poly::constant(scale);
            if !self.apply_zero_facts(aligned.rem(&scale)).is_zero() {
                continue;
            }
            let bound = aligned.quot(&scale);
            if self.positive_denominator_on_defined_atom(d)
                && self.nonneg_steps(
                    d.mul(&bound.add(&Poly::constant(1)))
                        .sub(&Poly::constant(1))
                        .sub(n),
                    depth - 1,
                )
            {
                return true;
            }
        }
        // An exact remainder inside its established fundamental interval
        // is its numerator. The subgoals have no quotient/remainder atoms,
        // so this cannot introduce recursive speculative floor expressions.
        for atom in e.atoms() {
            let Atom::Rem(numerator, denominator) = &atom else {
                continue;
            };
            if denominator.as_constant().is_none_or(|value| value <= 0)
                || numerator
                    .atoms()
                    .iter()
                    .any(|atom| matches!(atom, Atom::Quot(..) | Atom::Rem(..)))
            {
                continue;
            }
            let upper = denominator.sub(&Poly::constant(1)).sub(numerator);
            if self.nonneg_steps(numerator.as_ref().clone(), depth - 1)
                && self.nonneg_steps(upper, depth - 1)
                && self.nonneg_steps(e.subst(&atom, numerator), depth - 1)
            {
                return true;
            }
        }
        // For a positive common divisor, floor is monotone and commutes with
        // integer translation: c + floor(a/d) >= floor(b/d) follows from
        // a + c*d >= b.
        for positive in e.atoms() {
            let Atom::Quot(a, d) = &positive else {
                continue;
            };
            if !self.positive_denominator_on_defined_atom(d) {
                continue;
            }
            let positive_term = Poly::atom(positive.clone());
            if e.linear_in(&positive).is_none_or(|(c, _)| c != 1) {
                continue;
            }
            for negative in e.atoms() {
                let Atom::Quot(b, other_d) = &negative else {
                    continue;
                };
                if d != other_d || e.linear_in(&negative).is_none_or(|(c, _)| c != -1) {
                    continue;
                }
                let constant = Poly::constant(e.constant_term());
                let rest = e
                    .sub(&positive_term)
                    .add(&Poly::atom(negative.clone()))
                    .sub(&constant);
                if (rest.is_zero() || self.nonneg_steps(rest, depth - 1))
                    && self.nonneg_steps(a.add(&constant.mul(d)).sub(b), depth - 1)
                {
                    return true;
                }
            }
        }
        // Rewrite a quotient or remainder atom through the division identity.
        for atom in e.atoms() {
            match &atom {
                Atom::Quot(n, d) => {
                    if let Some(rewritten) = self.rewrite_numerator(&e, n, d, &atom) {
                        if self.nonneg_steps(rewritten, depth - 1) {
                            return true;
                        }
                    }
                }
                Atom::Rem(n, d) => {
                    if let Some(rewritten) =
                        self.rewrite_numerator(&e, n, d, &Atom::Quot(n.clone(), d.clone()))
                    {
                        if self.nonneg_steps(rewritten, depth - 1) {
                            return true;
                        }
                    }
                }
                Atom::Symbol(_) | Atom::Foreign(_) => {}
            }
        }
        // A quotient is monotone in its numerator.
        for atom in e.atoms() {
            if let Atom::Quot(n, d) = &atom {
                if !self.positive_denominator_on_defined_atom(d) {
                    continue;
                }
                let Some(direction) = self.monotone(&e, &atom) else {
                    continue;
                };
                let (lo, hi) = self.interval_over(n, &|_| true);
                let bound = match direction {
                    Monotone::Upper => self.quot_on_positive_denominator(&hi, d),
                    Monotone::Lower => self.quot_on_positive_denominator(&lo, d),
                };
                if bound != Poly::atom(atom.clone()) {
                    let substituted = e.subst(&atom, &bound);
                    if substituted != e && self.nonneg_steps(substituted, depth - 1) {
                        return true;
                    }
                }
            }
        }
        // A quotient with unit coefficient over a positive denominator:
        // `n / d + r >= 0` iff `n + r*d >= 0`, because `r` is an integer.
        for atom in e.atoms() {
            let Atom::Quot(n, d) = &atom else {
                continue;
            };
            let Some((1, rest)) = e.linear_in(&atom) else {
                continue;
            };
            let positive = self.positive_denominator_on_defined_atom(d)
                || self.nonneg_steps(d.sub(&Poly::constant(1)), depth - 1);
            if positive && self.nonneg_steps(n.add(&rest.mul(d)), depth - 1) {
                return true;
            }
        }
        // A positive monomial of atoms with nonnegative lower bounds is at
        // least the product of those bounds, whatever the powers.
        let lowered = self.lower_positive_monomials(&e);
        if lowered != e && self.nonneg_steps(lowered, depth - 1) {
            return true;
        }
        for substituted in substitutions {
            if self.nonneg_steps(substituted, depth - 1) {
                return true;
            }
        }
        // `e = (e - f) + f` for an assumed nonnegative `f`.
        for assumed in Rc::clone(&self.assumed).iter() {
            if self.nonneg_steps(e.sub(assumed), depth - 1) {
                return true;
            }
        }
        false
    }

    /// Rule 6: the bound of `atom` that cannot raise `e`, when one exists.
    /// `atom` occurs to the first power in every monomial `c * atom * R` that
    /// contains it, every such `c` has one sign, and every cofactor `R` is
    /// structurally nonnegative: each of its atoms is nonnegative by the
    /// implicit rules or a nonnegative lower bound, or occurs to an even power.
    fn monotone(&self, e: &Poly, atom: &Atom) -> Option<Monotone> {
        let mut direction = None;
        for (monomial, coefficient) in &e.terms {
            let Some(power) = monomial.get(atom) else {
                continue;
            };
            if *power != 1 {
                return None;
            }
            let cofactor_nonnegative = monomial.iter().all(|(factor, power)| {
                factor == atom
                    || power % 2 == 0
                    || self.nonnegative_atom(factor, &mut HashSet::new())
            });
            if !cofactor_nonnegative {
                return None;
            }
            let sign = if *coefficient > 0 {
                Monotone::Lower
            } else {
                Monotone::Upper
            };
            if direction.replace(sign).is_some_and(|prior| prior != sign) {
                return None;
            }
        }
        direction
    }

    /// Replace every positive-coefficient monomial whose atoms all have a
    /// nonnegative lower bound by the product of those bounds. Each atom is
    /// its own bound when it is nonnegative and has no better one.
    fn lower_positive_monomials(&self, e: &Poly) -> Poly {
        let mut out = Poly::default();
        for (monomial, coefficient) in &e.terms {
            let mut term = Poly::constant(*coefficient);
            let mut lowered = *coefficient > 0;
            if lowered {
                for (atom, power) in monomial {
                    let bound = match atom {
                        Atom::Symbol(symbol) => self
                            .lowers_of(*symbol)
                            .iter()
                            .find(|lower| self.nonnegative_polynomial(lower, &mut HashSet::new()))
                            .cloned(),
                        _ => None,
                    };
                    let bound = match bound {
                        Some(bound) => bound,
                        None if self.nonnegative_atom(atom, &mut HashSet::new()) => {
                            Poly::atom(atom.clone())
                        }
                        None => {
                            lowered = false;
                            break;
                        }
                    };
                    for _ in 0..*power {
                        term = term.mul(&bound);
                    }
                }
            }
            if !lowered {
                term = Poly::default();
                term.insert(monomial.clone(), *coefficient);
            }
            out = out.add(&term);
        }
        out
    }

    /// Replace a symbol that is the numerator of `q = n / d` by `d * q + r`.
    fn rewrite_numerator(&self, e: &Poly, n: &Poly, d: &Poly, q: &Atom) -> Option<Poly> {
        let symbol = match single_atom_of(n) {
            Some(Atom::Symbol(s)) => Atom::Symbol(s),
            _ => return None,
        };
        let r = Poly::atom(Atom::Rem(Rc::new(n.clone()), Rc::new(d.clone())));
        let replacement = d.mul(&Poly::atom(q.clone())).add(&r);
        let out = e.subst(&symbol, &replacement);
        if out == *e {
            None
        } else {
            Some(out)
        }
    }

    fn apply_zero_facts(&self, e: Poly) -> Poly {
        self.exact.apply(e)
    }

    /// Interval arithmetic over symbolic ends, bounding only the symbols
    /// `bound` accepts.
    fn interval_over(&self, e: &Poly, bound: &dyn Fn(SymbolId) -> bool) -> (Poly, Poly) {
        let mut lo = Poly::default();
        let mut hi = Poly::default();
        for (m, c) in &e.terms {
            // Endpoint multiplication is monotone only when every factor is
            // nonnegative. Preserve a signed monomial exactly; even bounding
            // a different nonnegative factor can reverse its inequality.
            // A signed affine term is monotone according to its coefficient;
            // positivity is needed only for products and higher powers.
            let affine = m.len() == 1 && m.values().next() == Some(&1);
            if !affine
                && m.keys()
                    .any(|a| !self.nonnegative_atom(a, &mut HashSet::new()))
            {
                let mut exact = Poly::default();
                exact.insert(m.clone(), *c);
                lo = lo.add(&exact);
                hi = hi.add(&exact);
                continue;
            }
            let bounds: Vec<_> = m
                .iter()
                .map(|(a, k)| (a, *k, self.atom_bounds_over(a, bound)))
                .collect();
            if !affine
                && bounds
                    .iter()
                    .any(|(_, _, (l, _))| !self.nonnegative_polynomial(l, &mut HashSet::new()))
            {
                let mut exact = Poly::default();
                exact.insert(m.clone(), *c);
                lo = lo.add(&exact);
                hi = hi.add(&exact);
                continue;
            }
            let mut lo_term = Poly::constant(*c);
            let mut hi_term = Poly::constant(*c);
            for (a, k, (l, u)) in bounds {
                for _ in 0..k {
                    if *c >= 0 {
                        lo_term = lo_term.mul(&l);
                        match &u {
                            Some(u) => hi_term = hi_term.mul(u),
                            None => hi_term = hi_term.mul(&Poly::atom(a.clone())),
                        }
                    } else {
                        hi_term = hi_term.mul(&l);
                        match &u {
                            Some(u) => lo_term = lo_term.mul(u),
                            None => lo_term = lo_term.mul(&Poly::atom(a.clone())),
                        }
                    }
                }
            }
            lo = lo.add(&lo_term);
            hi = hi.add(&hi_term);
        }
        (lo, hi)
    }

    fn word_dtype(&self, node: AnyExpr) -> Option<DType> {
        match self.arena.view(node) {
            NodeView::ScalarInteger { operation, operands } => {
                let AnyExpr::Int(value) = node else { return None; };
                if !self.facts.scalar_defined(self.arena, value) { return None; }
                let types = operands.iter().map(|operand| operand.dtype(self.arena)).collect::<Vec<_>>();
                Some(crate::reference_math::scalar_recipe(operation, &types).output().ty())
            }
            _ => None,
        }
    }

    fn atom_bounds_over(&self, a: &Atom, bound: &dyn Fn(SymbolId) -> bool) -> (Poly, Option<Poly>) {
        match a {
            Atom::Rem(_, d) => {
                let upper = self
                    .positive_denominator_on_defined_atom(d)
                    .then(|| d.sub(&Poly::constant(1)));
                (Poly::constant(0), upper)
            }
            Atom::Quot(n, d) => {
                if !self.nonnegative_atom(a, &mut HashSet::new()) {
                    let exact = Poly::atom(a.clone());
                    return (exact.clone(), Some(exact));
                }
                let (lo, hi) = self.interval_over(n, bound);
                // Accepted integer division has a positive denominator, so
                // floor division is monotone even when that denominator is a
                // symbolic shape extent. Keeping the quotient here is what
                // proves row-major bounds such as
                // `(M*N - 1) / N == M - 1`.
                let lower = self.quot_on_positive_denominator(&lo, d);
                if !self.nonnegative_polynomial(&lower, &mut HashSet::new()) {
                    let exact = Poly::atom(a.clone());
                    return (exact.clone(), Some(exact));
                }
                (lower, Some(self.quot_on_positive_denominator(&hi, d)))
            }
            Atom::Symbol(s) => {
                if bound(*s) {
                    match self.facts.lower_poly(self.arena, *s) {
                        Some(lower) if self.nonnegative_polynomial(&lower, &mut HashSet::new()) => {
                            (lower, self.facts.upper_poly(self.arena, *s))
                        }
                        None => (Poly::symbol(*s), Some(Poly::symbol(*s))),
                        Some(_) => (Poly::symbol(*s), Some(Poly::symbol(*s))),
                    }
                } else {
                    (Poly::symbol(*s), Some(Poly::symbol(*s)))
                }
            }
            Atom::Foreign(f) => {
                if let Some(dtype) = self.word_dtype(f.node) {
                    return match dtype.integer_bounds() {
                        Some((lo, hi)) => {
                            let lower = i64::try_from(lo)
                                .map(Poly::constant)
                                .unwrap_or_else(|_| Poly::atom(a.clone()));
                            // Bounds outside i64 (such as u64::MAX) have no i64 polynomial constant.
                            let upper = i64::try_from(hi).ok().map(Poly::constant);
                            (lower, upper)
                        }
                        None => (Poly::atom(a.clone()), Some(Poly::atom(a.clone()))),
                    };
                }
                if let NodeView::Binary {
                    op,
                    lhs: AnyExpr::Int(lhs),
                    rhs: AnyExpr::Int(rhs),
                } = self.arena.view(f.node)
                {
                    let left = normalize_int(self.arena, lhs);
                    let right = normalize_int(self.arena, rhs);
                    if op == BinaryOp::Min {
                        let lower = if self.nonnegative_polynomial(&left, &mut HashSet::new())
                            && self.nonnegative_polynomial(&right, &mut HashSet::new())
                        {
                            Poly::constant(0)
                        } else {
                            Poly::atom(a.clone())
                        };
                        let (_, left_upper) = self.interval_over(&left, bound);
                        let (_, right_upper) = self.interval_over(&right, bound);
                        // Either operand independently bounds min from above.
                        // Prefer an established tighter endpoint, or a concrete
                        // bound when symbolic endpoints are not ordered.
                        let upper = if self.nonnegative_polynomial(
                            &self.apply_zero_facts(left_upper.sub(&right_upper)),
                            &mut HashSet::new(),
                        ) || (right_upper.as_constant().is_some()
                            && left_upper.as_constant().is_none())
                        {
                            right_upper
                        } else {
                            left_upper
                        };
                        return (lower, Some(upper));
                    }
                    if op == BinaryOp::Max {
                        let (left_lower, _) = self.interval_over(&left, bound);
                        let (right_lower, _) = self.interval_over(&right, bound);
                        // Either operand independently bounds max from below.
                        let lower = if self.nonnegative_polynomial(
                            &self.apply_zero_facts(right_lower.sub(&left_lower)),
                            &mut HashSet::new(),
                        ) || (right_lower.as_constant().is_some()
                            && left_lower.as_constant().is_none())
                        {
                            right_lower
                        } else {
                            left_lower
                        };
                        let lower = if self.nonnegative_atom(a, &mut HashSet::new())
                            && !self.nonnegative_polynomial(&lower, &mut HashSet::new())
                        {
                            Poly::constant(0)
                        } else {
                            lower
                        };
                        return (lower, Some(Poly::atom(a.clone())));
                    }
                }
                if matches!(
                    f.node,
                    AnyExpr::Nat(_) | AnyExpr::Bool(_) | AnyExpr::Duration(_)
                ) {
                    (Poly::constant(0), None)
                } else {
                    let exact = Poly::atom(a.clone());
                    (exact.clone(), Some(exact))
                }
            }
        }
    }

    fn nonnegative_polynomial(&self, value: &Poly, visiting: &mut HashSet<SymbolId>) -> bool {
        // The search restores `visiting` on return, so from an empty guard
        // the result depends on the value and the unchanged facts alone.
        if !visiting.is_empty() {
            return self.structural_nonnegative(value, visiting);
        }
        if let Some(known) = self.prepared.structural.borrow().get(value) {
            return *known;
        }
        let known = self.structural_nonnegative(value, visiting);
        self.prepared.structural.borrow_mut().insert(value.clone(), known);
        known
    }

    fn structural_nonnegative(&self, value: &Poly, visiting: &mut HashSet<SymbolId>) -> bool {
        value.valid
            && (self.assumed.iter().any(|assumed| {
                // Exact reached facts imply their weaker constant bounds,
                // without recursive sign queries or another proof search.
                self.apply_zero_facts(value.sub(assumed))
                    .as_constant()
                    .is_some_and(|gap| gap >= 0)
            }) || value.terms.iter().all(|(factors, coefficient)| {
                *coefficient >= 0
                    && factors
                        .keys()
                        .all(|factor| self.nonnegative_atom(factor, visiting))
            }))
    }

    /// A quotient/remainder atom is evaluated only when its denominator is
    /// nonzero. A denominator already known nonnegative is therefore positive
    /// on every execution where that atom has a value.
    fn positive_denominator_on_defined_atom(&self, denominator: &Poly) -> bool {
        self.nonnegative_polynomial(denominator, &mut HashSet::new())
    }

    /// On a defined quotient with a nonnegative denominator, the denominator
    /// is positive and Euclidean `-1 / d` equals `-1`. Keep this rewrite in
    /// the proof engine, where the atom's definedness is available; the
    /// unconditional polynomial normalizer cannot make it.
    fn quot_on_positive_denominator(&self, numerator: &Poly, denominator: &Poly) -> Poly {
        let quotient = numerator.quot(denominator);
        if !self.positive_denominator_on_defined_atom(denominator) {
            return quotient;
        }
        let minus_one = Poly::constant(-1);
        let boundary = Atom::Quot(Rc::new(minus_one.clone()), Rc::new(denominator.clone()));
        quotient.subst(&boundary, &minus_one)
    }

    fn nonnegative_atom(&self, atom: &Atom, visiting: &mut HashSet<SymbolId>) -> bool {
        // As for polynomials: from an empty guard the sign is a function of
        // the atom and the unchanged facts alone.
        if !visiting.is_empty() {
            return self.atom_sign(atom, visiting);
        }
        if let Some(known) = self.prepared.atom_signs.borrow().get(atom) {
            return *known;
        }
        let known = self.atom_sign(atom, visiting);
        self.prepared
            .atom_signs
            .borrow_mut()
            .insert(atom.clone(), known);
        known
    }

    fn atom_sign(&self, atom: &Atom, visiting: &mut HashSet<SymbolId>) -> bool {
        match atom {
            Atom::Symbol(symbol) => {
                if self.arena.symbol_sort(*symbol) == crate::expr::SymbolSort::Nat {
                    return true;
                }
                if !visiting.insert(*symbol) {
                    return false;
                }
                let proved = self
                    .facts
                    .lower
                    .get(symbol)
                    .into_iter()
                    .chain(
                        self.facts
                            .extra_lower
                            .iter()
                            .filter(|(bounded, lower)| {
                                bounded == symbol && self.facts.lower.get(symbol) != Some(lower)
                            })
                            .map(|(_, lower)| lower),
                    )
                    .any(|lower| {
                        self.nonnegative_polynomial(&normalize_int(self.arena, *lower), visiting)
                    });
                visiting.remove(symbol);
                proved
            }
            Atom::Rem(..) => true,
            Atom::Foreign(f) => {
                if self
                    .word_dtype(f.node)
                    .and_then(DType::integer_bounds)
                    .is_some_and(|(lo, _)| lo >= 0)
                {
                    return true;
                }
                if let NodeView::Binary {
                    op,
                    lhs: AnyExpr::Int(lhs),
                    rhs: AnyExpr::Int(rhs),
                } = self.arena.view(f.node)
                {
                    let left =
                        self.nonnegative_polynomial(&normalize_int(self.arena, lhs), visiting);
                    let right =
                        self.nonnegative_polynomial(&normalize_int(self.arena, rhs), visiting);
                    if op == BinaryOp::Min {
                        return left && right;
                    }
                    if op == BinaryOp::Max {
                        return left || right;
                    }
                }
                matches!(
                    f.node,
                    AnyExpr::Nat(_) | AnyExpr::Bool(_) | AnyExpr::Duration(_)
                )
            }
            Atom::Quot(numerator, denominator) => {
                self.nonnegative_polynomial(numerator, visiting)
                    // Denominator positivity is another dependency of this same sign
                    // query. Keep active bound symbols so cyclic premises cannot
                    // justify themselves; other bounds remain available.
                    && self.nonnegative_polynomial(denominator, visiting)
            }
        }
    }
}

fn finite_choice(arena: &ExprArena, value: BoolExpr) -> Option<(SymbolId, Vec<i64>)> {
    if let Some((NaryOp::Any, parts)) = Facts::boolean_operands(arena, value) {
        let mut combined: Option<(SymbolId, Vec<i64>)> = None;
        for part in parts {
            let (symbol, values) = finite_choice(arena, part)?;
            match &mut combined {
                None => combined = Some((symbol, values)),
                Some((prior, all)) if *prior == symbol => all.extend(values),
                _ => return None,
            }
        }
        return combined;
    }
    let NodeView::Cmp {
        op: CmpOp::Eq,
        lhs: AnyExpr::Int(lhs),
        rhs: AnyExpr::Int(rhs),
    } = arena.view(value.into())
    else {
        return None;
    };
    let (expression, value) = if let Some(value) = constant(arena, rhs) {
        (lhs, value)
    } else {
        (rhs, constant(arena, lhs)?)
    };
    let Atom::Symbol(symbol) = single_atom_of(&normalize_int(arena, expression))? else {
        return None;
    };
    Some((symbol, vec![value]))
}
fn collect_finite_choices(
    arena: &ExprArena,
    value: BoolExpr,
    needed: &[SymbolId],
    domains: &mut BTreeMap<SymbolId, Vec<i64>>,
) {
    if let Some((NaryOp::All, parts)) = Facts::boolean_operands(arena, value) {
        for part in parts {
            collect_finite_choices(arena, part, needed, domains);
        }
    } else if let Some((symbol, mut values)) = finite_choice(arena, value) {
        if !needed.contains(&symbol) {
            return;
        }
        values.sort_unstable();
        values.dedup();
        match domains.get_mut(&symbol) {
            Some(existing) => existing.retain(|value| values.contains(value)),
            None => {
                domains.insert(symbol, values);
            }
        }
    }
}

/// Keep finite recipe correlations while leaving ordinary symbolic coefficients
/// symbolic. Every case transfers the original facts and uses the existing
/// required proof; a missing finite domain or budget overflow proves nothing.
fn finite_case_boolean(source: &ExprArena, facts: &Facts, goal: BoolExpr) -> bool {
    let needed = source.free_symbols(goal.into());
    let mut domains = BTreeMap::new();
    for known in &facts.boolean {
        collect_finite_choices(source, *known, &needed, &mut domains);
    }
    let mut selected = Vec::new();
    let mut cases = 1usize;
    for symbol in needed {
        let Some(values) = domains.remove(&symbol) else {
            continue;
        };
        if values.is_empty()
            || !matches!(
                source.symbol_sort(symbol),
                crate::expr::SymbolSort::Int | crate::expr::SymbolSort::Nat
            )
        {
            return false;
        }
        let Some(count) = cases
            .checked_mul(values.len())
            .filter(|count| *count <= 256)
        else {
            return false;
        };
        cases = count;
        selected.push((symbol, values));
    }
    if selected.is_empty() {
        return false;
    }
    fn every(
        source: &ExprArena,
        facts: &Facts,
        goal: BoolExpr,
        remaining: &[(SymbolId, Vec<i64>)],
        assignments: &mut BTreeMap<SymbolId, i64>,
    ) -> bool {
        if let Some(((symbol, values), rest)) = remaining.split_first() {
            return values.iter().all(|value| {
                assignments.insert(*symbol, *value);
                every(source, facts, goal, rest, assignments)
            });
        }
        let mut destination = ExprArena::new();
        let mut symbols = BTreeMap::new();
        // Unsupported sorts conservatively leave this proof to the normal path.
        let mut needed = source.free_symbols(goal.into());
        for expression in facts
            .zero
            .iter()
            .chain(&facts.assumed)
            .chain(&facts.nonzero)
            .chain(facts.lower.values())
            .chain(facts.upper.values())
            .chain(facts.extra_lower.iter().map(|(_, bound)| bound))
            .chain(facts.extra_upper.iter().map(|(_, bound)| bound))
        {
            needed.extend(source.free_symbols((*expression).into()));
        }
        needed.extend(facts.lower.keys().chain(facts.upper.keys()).copied());
        needed.extend(
            facts
                .extra_lower
                .iter()
                .chain(&facts.extra_upper)
                .map(|(symbol, _)| *symbol),
        );
        for expression in &facts.boolean {
            needed.extend(source.free_symbols((*expression).into()));
        }
        needed.sort_unstable();
        needed.dedup();
        for symbol in needed {
            let sort = source.symbol_sort(symbol);
            let expression = match (sort, assignments.get(&symbol)) {
                (crate::expr::SymbolSort::Int, Some(value)) => destination.int(*value).into(),
                (crate::expr::SymbolSort::Nat, Some(value)) => {
                    let Ok(value) = u64::try_from(*value) else {
                        return false;
                    };
                    destination.nat(value).into()
                }
                (crate::expr::SymbolSort::Int, None) => {
                    let fresh = destination.checker_variable(sort);
                    destination.int_symbol(fresh).into()
                }
                (crate::expr::SymbolSort::Nat, None) => {
                    let fresh = destination.checker_variable(sort);
                    destination.nat_symbol(fresh).into()
                }
                _ => return false,
            };
            symbols.insert(symbol, expression);
        }
        let mut map = |symbol: SymbolId, _: &mut ExprArena| symbols[&symbol];
        let mut transferred = Facts::new();
        for (symbol, bound) in facts.lower_bounds() {
            let value = match symbols[&symbol] {
                AnyExpr::Int(value) => value,
                AnyExpr::Nat(value) => destination.int_from_nat(value),
                _ => return false,
            };
            let bound = super::xfer::transfer_int(source, bound, &mut destination, &mut map);
            let difference = destination.int_sub(value, bound);
            transferred.assume_nonnegative(&mut destination, difference);
        }
        for (symbol, bound) in facts.upper_bounds() {
            let value = match symbols[&symbol] {
                AnyExpr::Int(value) => value,
                AnyExpr::Nat(value) => destination.int_from_nat(value),
                _ => return false,
            };
            let bound = super::xfer::transfer_int(source, bound, &mut destination, &mut map);
            let difference = destination.int_sub(bound, value);
            transferred.assume_nonnegative(&mut destination, difference);
        }
        for (binding, meaning) in &facts.definitions {
            let AnyExpr::Int(value) = symbols[binding] else { return false; };
            let meaning = super::xfer::transfer_int(source, *meaning, &mut destination, &mut map);
            let difference = destination.int_sub(value, meaning);
            transferred.assume_zero(&destination, difference);
        }
        for expression in &facts.zero {
            let value = super::xfer::transfer_int(source, *expression, &mut destination, &mut map);
            transferred.assume_zero(&destination, value);
        }
        for expression in &facts.assumed {
            let value = super::xfer::transfer_int(source, *expression, &mut destination, &mut map);
            transferred.assume_nonnegative(&mut destination, value);
        }
        for expression in &facts.nonzero {
            let value = super::xfer::transfer_int(source, *expression, &mut destination, &mut map);
            transferred.assume_nonzero(&destination, value);
        }
        for expression in &facts.boolean {
            let value = super::xfer::transfer_bool(source, *expression, &mut destination, &mut map);
            transferred.assume_boolean(value);
        }
        transferred.refine_booleans(&mut destination);
        let value = super::xfer::transfer_bool(source, goal, &mut destination, &mut map);
        transferred.boolean(&mut destination, value)
    }
    every(source, facts, goal, &selected, &mut BTreeMap::new())
}

/// Exact exhaustive evidence from whole established finite domains. A budget
/// limit or an undefined member leaves the ordinary proof authoritative.
fn finite_domain_nonnegative(arena: &ExprArena, facts: &Facts, goal: IntExpr) -> bool {
    const MAX_CASES: usize = 256;
    let needed = symbols(arena, goal);
    if needed.is_empty() {
        return false;
    }
    let mut domains = BTreeMap::new();
    for known in &facts.boolean {
        collect_finite_choices(arena, *known, &needed, &mut domains);
    }
    let mut cases = 1usize;
    let mut selected = Vec::new();
    for symbol in needed {
        if !matches!(
            arena.symbol_sort(symbol),
            crate::expr::SymbolSort::Int | crate::expr::SymbolSort::Nat
        ) {
            return false;
        }
        let Some(values) = domains.remove(&symbol) else {
            return false;
        };
        // An inconsistent domain is not used as a shortcut for vacuity here.
        if values.is_empty() {
            return false;
        }
        let Some(count) = cases
            .checked_mul(values.len())
            .filter(|count| *count <= MAX_CASES)
        else {
            return false;
        };
        cases = count;
        selected.push((symbol, values));
    }
    fn every(
        arena: &ExprArena,
        goal: IntExpr,
        domains: &[(SymbolId, Vec<i64>)],
        values: &mut crate::expr::Assignment,
    ) -> bool {
        let Some(((symbol, choices), remaining)) = domains.split_first() else {
            return arena
                .eval_int_i64(goal, values)
                .is_ok_and(|value| value >= 0);
        };
        choices.iter().all(|value| {
            let assigned = match arena.symbol_sort(*symbol) {
                crate::expr::SymbolSort::Int => crate::expr::SymbolValue::Int((*value).into()),
                crate::expr::SymbolSort::Nat => {
                    let Ok(value) = u64::try_from(*value) else {
                        return false;
                    };
                    crate::expr::SymbolValue::Nat(value.into())
                }
                _ => return false,
            };
            values.bind(*symbol, assigned);
            every(arena, goal, remaining, values)
        })
    }
    every(arena, goal, &selected, &mut crate::expr::Assignment::new())
}
