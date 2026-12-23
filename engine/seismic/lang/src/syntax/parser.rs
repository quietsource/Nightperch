//! Recursive-descent parser with Pratt expression parsing.
use super::ast::*;
use super::lexer::lex;
use super::token::{Kw, Op, Tok, Token};
use crate::check::ir::MAX_NESTING;
use crate::checked::{ConstantBody, ConstantFunction, DiagnosticRule, Encoded};
use crate::span::{Diagnostic, Span};
use std::collections::BTreeMap;

/// Parse one file of a source set whose module constants are `constants`
/// and constant functions `functions` (every file's `const` declarations): a
/// name of a constant in an expression is its integer literal, and a binding
/// may not take one's name; a call of a constant function is its body at the
/// call's arguments.
pub(crate) fn parse(
    text: &str,
    constants: &BTreeMap<String, u64>,
    functions: &BTreeMap<String, ConstantFunction>,
) -> Result<File, Diagnostic> {
    let tokens = lex(text)?;
    Parser { tokens, pos: 0, constants: constants.clone(), functions: functions.clone(), open: 0 }.file()
}

/// `body`, a constant function's, as an expression at `span`, each of its
/// parameters (`parameters`, in order) the argument in its place.
fn called(body: &ConstantBody, parameters: &[String], arguments: &[Expr], span: Span) -> Expr {
    let binary = |op, left: &ConstantBody, right: &ConstantBody| ExprKind::Binary {
        op,
        lhs: Box::new(called(left, parameters, arguments, span)),
        rhs: Box::new(called(right, parameters, arguments, span)),
    };
    let kind = match body {
        ConstantBody::Constant(value) => ExprKind::Int(*value),
        ConstantBody::Parameter(name) => {
            let parameter = parameters
                .iter()
                .position(|parameter| parameter == name)
                .unwrap_or_else(|| panic!("a constant function reads only its parameters, not `{name}`"));
            return arguments[parameter].clone();
        }
        ConstantBody::Add(left, right) => binary(BinaryOp::Add, left, right),
        ConstantBody::Sub(left, right) => binary(BinaryOp::Sub, left, right),
        ConstantBody::Mul(left, right) => binary(BinaryOp::Mul, left, right),
        ConstantBody::Div(left, right) => binary(BinaryOp::Div, left, right),
        ConstantBody::Rem(left, right) => binary(BinaryOp::Rem, left, right),
    };
    Expr { kind, span }
}

/// Binding powers, shared with the printer. Binary operators use twice their `precedence()`
/// so that `..` fits between the comparisons and every arithmetic and bit operator.
pub(super) fn binary_bp(op: BinaryOp) -> u8 {
    op.precedence() * 2
}
pub(super) const RANGE_BP: u8 = 9;
pub(super) const NOT_BP: u8 = NOT_PRECEDENCE * 2;
pub(super) const UNARY_BP: u8 = UNARY_PRECEDENCE * 2;

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    constants: BTreeMap<String, u64>,
    functions: BTreeMap<String, ConstantFunction>,
    /// The statements, expressions, patterns and types open on the parse's
    /// path ([`Parser::nested`]).
    open: usize,
}

/// How deep `expr` nests: its levels on its deepest path, each expression
/// one, as a checked body counts them. Measured without recursion, so a
/// tree of any depth is measured on the parser's stack.
fn nesting(expr: &Expr) -> usize {
    let mut deepest = 0;
    let mut open: Vec<(&Expr, usize)> = vec![(expr, 1)];
    while let Some((expr, level)) = open.pop() {
        deepest = deepest.max(level);
        let below: Vec<&Expr> = match &expr.kind {
            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Inf | ExprKind::Bool(_) | ExprKind::Name(_) => Vec::new(),
            ExprKind::Tuple(items) => items.iter().collect(),
            ExprKind::Range { lo, hi } => vec![&**lo, &**hi],
            ExprKind::Tensor { shape, .. } => shape.iter().collect(),
            ExprKind::Call { callee, bindings, args } => std::iter::once(&**callee)
                .chain(bindings.iter().map(|(_, value)| value))
                .chain(args.iter().map(|arg| &arg.value))
                .collect(),
            ExprKind::Index { base, indices } => std::iter::once(&**base)
                .chain(indices.iter().flat_map(|index| match index {
                    Index::Expr(value) => vec![value],
                    Index::Slice { start, end } => start.iter().chain(end).collect(),
                }))
                .collect(),
            ExprKind::Attr { base, .. } => vec![&**base],
            ExprKind::Unary { expr, .. } => vec![&**expr],
            ExprKind::Binary { lhs, rhs, .. } => vec![&**lhs, &**rhs],
        };
        open.extend(below.into_iter().map(|child| (child, level + 1)));
    }
    deepest
}

type PResult<T> = Result<T, Diagnostic>;

fn binary_op(tok: &Tok) -> Option<BinaryOp> {
    Some(match tok {
        Tok::Kw(Kw::Or) => BinaryOp::Or,
        Tok::Kw(Kw::And) => BinaryOp::And,
        Tok::Op(Op::EqEq) => BinaryOp::Eq,
        Tok::Op(Op::Ne) => BinaryOp::Ne,
        Tok::Op(Op::Lt) => BinaryOp::Lt,
        Tok::Op(Op::Le) => BinaryOp::Le,
        Tok::Op(Op::Gt) => BinaryOp::Gt,
        Tok::Op(Op::Ge) => BinaryOp::Ge,
        Tok::Op(Op::Pipe) => BinaryOp::BitOr,
        Tok::Op(Op::Caret) => BinaryOp::BitXor,
        Tok::Op(Op::Amp) => BinaryOp::BitAnd,
        Tok::Op(Op::Shl) => BinaryOp::Shl,
        Tok::Op(Op::Shr) => BinaryOp::Shr,
        Tok::Op(Op::Plus) => BinaryOp::Add,
        Tok::Op(Op::Minus) => BinaryOp::Sub,
        Tok::Op(Op::Star) => BinaryOp::Mul,
        Tok::Op(Op::Slash) => BinaryOp::Div,
        Tok::Op(Op::Percent) => BinaryOp::Rem,
        _ => return None,
    })
}

fn is_place(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Name(_) | ExprKind::Index { .. } | ExprKind::Attr { .. } => true,
        ExprKind::Tuple(items) => items.iter().all(is_place),
        _ => false,
    }
}

/// Top-level `and` conjuncts of a `where` clause.
fn conjuncts(e: Expr, out: &mut Vec<Expr>) {
    match e.kind {
        ExprKind::Binary {
            op: BinaryOp::And,
            lhs,
            rhs,
        } => {
            conjuncts(*lhs, out);
            conjuncts(*rhs, out);
        }
        _ => out.push(e),
    }
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.tokens[self.pos].tok
    }

    fn peek_at(&self, offset: usize) -> &Tok {
        let i = (self.pos + offset).min(self.tokens.len() - 1);
        &self.tokens[i].tok
    }

    fn span(&self) -> Span {
        self.tokens[self.pos].span
    }

    fn prev_span(&self) -> Span {
        self.tokens[self.pos.saturating_sub(1)].span
    }

    fn bump(&mut self) -> Token {
        let t = self.tokens[self.pos].clone();
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        t
    }

    fn at_op(&self, op: Op) -> bool {
        matches!(self.peek(), Tok::Op(o) if *o == op)
    }

    fn at_kw(&self, kw: Kw) -> bool {
        matches!(self.peek(), Tok::Kw(k) if *k == kw)
    }

    /// A contextual word: an ordinary name recognized by position.
    fn at_word(&self, word: &str) -> bool {
        matches!(self.peek(), Tok::Name(n) if n == word)
    }

    fn at_line_end(&self) -> bool {
        matches!(self.peek(), Tok::Newline | Tok::Dedent | Tok::Eof)
    }

    fn eat_op(&mut self, op: Op) -> bool {
        if self.at_op(op) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn eat_kw(&mut self, kw: Kw) -> bool {
        if self.at_kw(kw) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect_op(&mut self, op: Op) -> PResult<Span> {
        if self.at_op(op) {
            Ok(self.bump().span)
        } else {
            Err(self.error(format!(
                "expected `{}`, found {}",
                op.text(),
                self.peek().describe()
            )))
        }
    }

    fn expect_kw(&mut self, kw: Kw) -> PResult<Span> {
        if self.at_kw(kw) {
            Ok(self.bump().span)
        } else {
            Err(self.error(format!(
                "expected `{}`, found {}",
                kw.text(),
                self.peek().describe()
            )))
        }
    }

    fn expect_name(&mut self) -> PResult<Ident> {
        match self.peek().clone() {
            Tok::Name(name) => {
                let span = self.bump().span;
                Ok(Ident { name, span })
            }
            Tok::Kw(kw) => Err(self.error(format!(
                "expected a name, found `{}`, which is reserved",
                kw.text()
            ))),
            other => Err(self.error(format!("expected a name, found {}", other.describe()))),
        }
    }

    fn expect_newline(&mut self) -> PResult<()> {
        match self.peek() {
            Tok::Newline => {
                self.bump();
                Ok(())
            }
            Tok::Eof | Tok::Dedent => Ok(()),
            other => Err(self.error(format!("expected end of line, found {}", other.describe()))),
        }
    }

    fn error(&self, message: String) -> Diagnostic {
        Diagnostic::with_rule(DiagnosticRule::Syntax, self.span(), message)
    }

    /// `parse` with one more statement, expression, pattern or type open on
    /// the parse's path: refused past [`MAX_NESTING`], which bounds every
    /// walk of a body (this parse, the checker's, monomorphization's, the
    /// encode's and the decode's) by construction. Every recursion of the
    /// parser opens one; a chain that nests without it recursing (binary
    /// operators, postfix accesses) is measured where its expression ends
    /// ([`Parser::expr`]).
    fn nested<T>(&mut self, parse: impl FnOnce(&mut Self) -> PResult<T>) -> PResult<T> {
        if self.open == MAX_NESTING {
            return Err(self.too_deep(self.span()));
        }
        self.open += 1;
        let parsed = parse(self);
        self.open -= 1;
        parsed
    }

    fn too_deep(&self, span: Span) -> Diagnostic {
        Diagnostic::with_rule(
            DiagnosticRule::Nesting,
            span,
            format!("nested past the {MAX_NESTING} statements and expressions that bound a program's stack"),
        )
    }

    /// `item ("," item)*`
    fn comma_list<T>(&mut self, mut item: impl FnMut(&mut Self) -> PResult<T>) -> PResult<Vec<T>> {
        let mut items = vec![item(self)?];
        while self.eat_op(Op::Comma) {
            items.push(item(self)?);
        }
        Ok(items)
    }

    // ---- declarations ----

    fn file(&mut self) -> PResult<File> {
        let mut decls = Vec::new();
        let mut constants = Vec::new();
        let mut constant_functions = Vec::new();
        loop {
            while matches!(self.peek(), Tok::Newline) {
                self.bump();
            }
            match self.peek() {
                Tok::Eof => break,
                Tok::Kw(Kw::Const) if matches!(self.peek_at(2), Tok::Op(Op::LParen)) => {
                    constant_functions.push(self.const_fn_decl()?)
                }
                Tok::Kw(Kw::Const) => constants.push(self.const_decl()?),
                Tok::Kw(Kw::Fn) => decls.push(Decl::Fn(self.fn_decl()?)),
                Tok::Kw(Kw::Lower) => decls.push(Decl::Lower(self.lower_decl()?)),
                Tok::Kw(Kw::Native) => decls.push(Decl::Native(self.native_decl()?)),
                Tok::Name(word) if word == "projection" => {
                    decls.push(Decl::Projection(self.projection_decl()?))
                }
                Tok::Indent => {
                    return Err(self.error(
                        "unexpected indentation; declarations start at the left margin".into(),
                    ));
                }
                other => {
                    return Err(self.error(format!(
                        "expected `const`, `fn`, `lower`, `native`, or `projection`, found {}",
                        other.describe()
                    )));
                }
            }
        }
        Ok(File { decls, constants, constant_functions })
    }

    /// `const NAME = INTEGER`.
    fn const_decl(&mut self) -> PResult<ConstDecl> {
        let start = self.expect_kw(Kw::Const)?;
        let name = self.expect_name()?;
        self.expect_op(Op::Assign)?;
        let value = match self.peek().clone() {
            Tok::Int(value) => {
                self.bump();
                value
            }
            other => {
                return Err(self.error(format!(
                    "a module constant is an integer literal, found {}",
                    other.describe()
                )));
            }
        };
        let span = start.to(self.prev_span());
        self.expect_newline()?;
        Ok(ConstDecl { name, value, span })
    }

    /// `const NAME(PARAMETER, ..) = EXPR`.
    fn const_fn_decl(&mut self) -> PResult<ConstFnDecl> {
        let start = self.expect_kw(Kw::Const)?;
        let name = self.expect_name()?;
        self.expect_op(Op::LParen)?;
        let parameters = if self.at_op(Op::RParen) { Vec::new() } else { self.comma_list(Self::binding_name)? };
        self.expect_op(Op::RParen)?;
        self.expect_op(Op::Assign)?;
        let body = self.expr()?;
        let span = start.to(self.prev_span());
        self.expect_newline()?;
        Ok(ConstFnDecl { name, parameters, body, span })
    }

    /// A name a declaration binds (a parameter, a dimension, a `let` or
    /// `for` target, a native term, parameter or scratch buffer): never a
    /// module constant's.
    fn binding_name(&mut self) -> PResult<Ident> {
        let name = self.expect_name()?;
        if self.constants.contains_key(&name.name) {
            return Err(Diagnostic::with_rule(
                DiagnosticRule::Resolution,
                name.span,
                format!("`{}` is a module constant and cannot be bound", name.name),
            ));
        }
        Ok(name)
    }

    fn fn_decl(&mut self) -> PResult<FnDecl> {
        let start = self.span();
        self.expect_kw(Kw::Fn)?;
        let name = self.expect_name()?;
        let mut continued = false;
        let mut signature = self.signature(&mut continued, true)?;
        self.continue_header(&mut continued, true);
        if self.at_kw(Kw::For) {
            return Err(self.error(
                "backend code is written as `lower NAME … for BACKEND`; a `fn` is portable".into(),
            ));
        }
        let requires = self.requires_clause(&mut continued)?;
        signature.predicates = self.where_clause(&mut continued, true)?;
        self.expect_op(Op::Colon)?;
        let body = self.body(continued)?;
        Ok(FnDecl {
            signature,
            name,
            requires,
            body,
            span: start.to(self.prev_span()),
        })
    }

    fn lower_decl(&mut self) -> PResult<LowerDecl> {
        let start = self.expect_kw(Kw::Lower)?;
        let name = self.expect_name()?;
        let mut continued = false;
        self.continue_header(&mut continued, true);
        let signature = self.signature(&mut continued, true)?;
        self.continue_header(&mut continued, true);
        if !self.at_kw(Kw::For) {
            return Err(self.error(format!(
                "expected `for <target>` in a lowering, found {}",
                self.peek().describe()
            )));
        }
        self.bump();
        let target = self.expect_name()?;
        let requires = self.requires_clause(&mut continued)?;
        let predicates = self.where_clause(&mut continued, true)?;
        self.expect_op(Op::Colon)?;
        let body = self.body(continued)?;
        Ok(LowerDecl {
            name,
            signature,
            target,
            requires,
            predicates,
            body,
            span: start.to(self.prev_span()),
        })
    }

    fn native_decl(&mut self) -> PResult<NativeDecl> {
        let start = self.expect_kw(Kw::Native)?;
        let function = self.expect_name()?;
        self.expect_kw(Kw::For)?;
        let target = self.expect_name()?;
        if !self.at_word("from") {
            return Err(self.error(format!(
                "expected `from <source>`, found {}",
                self.peek().describe()
            )));
        }
        self.bump();
        let source = match self.peek().clone() {
            Tok::String(value) => {
                self.bump();
                value
            }
            other => {
                return Err(self.error(format!(
                    "expected a native source string, found {}",
                    other.describe()
                )));
            }
        };
        self.expect_op(Op::Colon)?;
        self.native_block_start("native declaration")?;
        let mut statics = Vec::new();
        if self.at_word("static") {
            self.bump();
            self.expect_op(Op::LParen)?;
            statics = self.comma_list(Self::expect_name)?;
            self.expect_op(Op::RParen)?;
            self.expect_newline()?;
        }
        let mut params = Vec::new();
        if self.at_word("params") {
            self.bump();
            self.expect_op(Op::LParen)?;
            params = self.comma_list(Self::native_param)?;
            self.expect_op(Op::RParen)?;
            self.expect_newline()?;
        }
        let mut elements = Vec::new();
        if self.at_word("elements") {
            self.bump();
            self.expect_op(Op::LParen)?;
            elements = self.comma_list(Self::native_elements)?;
            self.expect_op(Op::RParen)?;
            self.expect_newline()?;
        }
        let mut records = Vec::new();
        if self.at_word("records") {
            self.bump();
            self.expect_op(Op::LParen)?;
            records = self.comma_list(Self::native_record)?;
            self.expect_op(Op::RParen)?;
            self.expect_newline()?;
        }
        let mut terms = Vec::new();
        while matches!(self.peek(), Tok::Kw(Kw::Let)) {
            let begin = self.bump().span;
            let name = self.binding_name()?;
            self.expect_op(Op::Assign)?;
            let value = self.expr()?;
            self.expect_newline()?;
            terms.push(NativeTermDecl {
                name,
                value,
                span: begin.to(self.prev_span()),
            });
        }
        let mut constraint = None;
        if self.eat_kw(Kw::Where) {
            constraint = Some(self.expr()?);
            self.expect_newline()?;
        }
        let mut scratch = Vec::new();
        let mut project = None;
        loop {
            if self.at_word("scratch") {
                scratch.push(self.native_scratch()?);
                self.expect_newline()?;
            } else if self.at_word("project") && project.is_none() {
                let begin = self.bump().span;
                let projection = self.expect_name()?;
                // `project NAME emits (..)`: a producer's line, which takes
                // only the projection's emitted buffers.
                if self.at_word("emits") && matches!(self.peek_at(1), Tok::Op(Op::LParen)) {
                    let variant = Ident { name: "emits".to_owned(), span: self.span() };
                    let emits = self.project_emits()?;
                    project = Some(NativeProjectDecl {
                        projection,
                        variant,
                        weights: Vec::new(),
                        weight_overs: Vec::new(),
                        weight_planes: Vec::new(),
                        over: None,
                        served: Vec::new(),
                        shared: Vec::new(),
                        down: None,
                        groups: None,
                        parts: None,
                        mappings: Vec::new(),
                        gathered: None,
                        rows: None,
                        publishes: None,
                        ordered: Vec::new(),
                        guard: Vec::new(),
                        restated: Vec::new(),
                        operands: Vec::new(),
                        emits,
                        scratch_before: scratch.len(),
                        span: begin.to(self.prev_span()),
                    });
                    self.expect_newline()?;
                    continue;
                }
                let variant = self.expect_name()?;
                self.expect_op(Op::LParen)?;
                let mut weights = Vec::new();
                let mut weight_overs = Vec::new();
                let mut weight_planes = Vec::new();
                let mut served = Vec::new();
                let mut grouped = false;
                loop {
                    // A plane set in place of a weight: `planes (PLANE, ..)
                    // over (ROWS, WIDTH)`.
                    if self.at_word("planes") && matches!(self.peek_at(1), Tok::Op(Op::LParen)) {
                        let name = Ident { name: "planes".to_owned(), span: self.bump().span };
                        self.expect_op(Op::LParen)?;
                        weight_planes.push(self.comma_list(Self::expect_name)?);
                        self.expect_op(Op::RParen)?;
                        weights.push(name);
                        weight_overs.push(self.project_over()?);
                        served.push(1);
                    } else if self.eat_op(Op::LParen) {
                        let pair = self.comma_list(|parser| {
                            let name = parser.expect_name()?;
                            Ok((name, parser.project_over()?))
                        })?;
                        self.expect_op(Op::RParen)?;
                        served.push(pair.len());
                        for (name, over) in pair {
                            weights.push(name);
                            weight_overs.push(over);
                            weight_planes.push(Vec::new());
                        }
                        grouped = true;
                    } else {
                        weights.push(self.expect_name()?);
                        weight_overs.push(self.project_over()?);
                        weight_planes.push(Vec::new());
                        served.push(1);
                    }
                    if !self.eat_op(Op::Comma) {
                        break;
                    }
                }
                if !grouped {
                    served.clear();
                }
                self.expect_op(Op::RParen)?;
                let over = self.project_over()?;
                // A routed projection's second weights: the shared expert's
                // (`shared (..)`) or the expansion's down weight (`down (..)`).
                let mut shared = Vec::new();
                if self.at_word("shared") {
                    self.bump();
                    self.expect_op(Op::LParen)?;
                    shared = self.comma_list(Self::expect_name)?;
                    self.expect_op(Op::RParen)?;
                }
                let down = if self.at_word("down") {
                    self.bump();
                    self.expect_op(Op::LParen)?;
                    let down = self.expect_name()?;
                    self.expect_op(Op::RParen)?;
                    Some(down)
                } else {
                    None
                };
                let groups = if self.at_word("groups") {
                    self.bump();
                    Some(self.expect_name()?)
                } else {
                    None
                };
                let parts = if self.at_word("parts") {
                    self.bump();
                    Some(self.expect_name()?)
                } else {
                    None
                };
                let gathered = if self.at_word("gathered") {
                    self.bump();
                    Some(self.expect_name()?)
                } else {
                    None
                };
                let rows = if self.at_word("rows") {
                    self.bump();
                    Some(self.expect_name()?)
                } else {
                    None
                };
                let publishes = if self.at_word("publishes") {
                    let begin = self.bump().span;
                    self.expect_op(Op::LParen)?;
                    let result = match (self.at_word("result"), self.peek_at(1).clone()) {
                        (true, Tok::Int(ordinal)) => {
                            self.bump();
                            self.bump();
                            ordinal
                        }
                        _ => {
                            return Err(self.error(format!(
                                "a published result is named `result N`, found {}",
                                self.peek().describe()
                            )));
                        }
                    };
                    self.expect_op(Op::RParen)?;
                    Some(NativePublishDecl { result, span: begin.to(self.prev_span()) })
                } else {
                    None
                };
                let ordered = if self.at_word("ordered") {
                    self.bump();
                    self.expect_op(Op::LParen)?;
                    let ordered = self.comma_list(Self::expect_name)?;
                    self.expect_op(Op::RParen)?;
                    ordered
                } else {
                    Vec::new()
                };
                let operands = if self.at_word("operand") {
                    self.bump();
                    self.expect_op(Op::LParen)?;
                    let operands = self.comma_list(|parser| {
                        let source = if parser.at_word("emitted") {
                            OperandSourceDecl::Emitted(parser.bump().span)
                        } else if parser.at_word("values") {
                            parser.bump();
                            parser.expect_op(Op::LParen)?;
                            let function = parser.expect_name()?;
                            parser.expect_op(Op::RParen)?;
                            OperandSourceDecl::Values(function)
                        } else {
                            let parameter = parser.expect_name()?;
                            let at = if parser.at_word("at") {
                                parser.bump();
                                parser.expect_op(Op::LParen)?;
                                let at = parser.expect_name()?;
                                parser.expect_op(Op::RParen)?;
                                Some(at)
                            } else {
                                None
                            };
                            let within = if parser.at_word("within") {
                                parser.bump();
                                parser.expect_op(Op::LParen)?;
                                let first = parser.expect_name()?;
                                parser.expect_op(Op::Comma)?;
                                let count = parser.expect_name()?;
                                parser.expect_op(Op::RParen)?;
                                Some([first, count])
                            } else {
                                None
                            };
                            let norm = parser.operand_norm()?;
                            OperandSourceDecl::Parameter { parameter, at, within, norm }
                        };
                        let tiles = parser.operand_clause("tiles")?;
                        Ok(NativeOperandDecl { source, tiles })
                    })?;
                    self.expect_op(Op::RParen)?;
                    operands
                } else {
                    Vec::new()
                };
                let emits = if self.at_word("emits") { self.project_emits()? } else { Vec::new() };
                project = Some(NativeProjectDecl {
                    projection,
                    variant,
                    weights,
                    weight_overs,
                    weight_planes,
                    over,
                    served,
                    shared,
                    down,
                    groups,
                    parts,
                    mappings: Vec::new(),
                    gathered,
                    rows,
                    publishes,
                    ordered,
                    guard: Vec::new(),
                    restated: Vec::new(),
                    operands,
                    emits,
                    scratch_before: scratch.len(),
                    span: begin.to(self.prev_span()),
                });
                self.expect_newline()?;
            } else if project.is_some() && (self.at_kw(Kw::If) || self.at_word("unless")) {
                let conditions = self.native_conditions()?;
                if let Some(project) = project.as_mut() {
                    project.guard.extend(conditions);
                }
            } else if self.at_word("restate") && project.is_some() {
                self.bump();
                // `restate MAPPING` takes a projection's mapping.
                if matches!(self.peek(), Tok::Name(_)) && matches!(self.peek_at(1), Tok::Newline) {
                    let mapping = self.expect_name()?;
                    if let Some(project) = project.as_mut() {
                        project.mappings.push(mapping);
                    }
                    self.expect_newline()?;
                    continue;
                }
                // `restate NAME in ..` (or with a flag first) restates an entry-wide parameter;
                // `restate LAUNCH NAME in ..` a launch's.
                let entry_wide = self.at_word("arithmetic")
                    || self.at_word("form")
                    || matches!(self.peek_at(1), Tok::Kw(Kw::In));
                let launch = if entry_wide { None } else { Some(self.expect_name()?) };
                let param = self.native_param()?;
                if let Some(project) = project.as_mut() {
                    project.restated.push(NativeRestateDecl { launch, param });
                }
                self.expect_newline()?;
            } else {
                break;
            }
        }
        let mut launches = Vec::new();
        let mut repeat = None;
        loop {
            if self.at_word("launch") {
                launches.push(self.native_launch()?);
            } else if self.at_word("repeat") && repeat.is_none() {
                let begin = self.bump().span;
                self.expect_op(Op::LParen)?;
                let count = self.expr()?;
                self.expect_op(Op::RParen)?;
                self.expect_op(Op::Colon)?;
                self.native_block_start("repeat")?;
                let first = launches.len();
                while self.at_word("launch") {
                    launches.push(self.native_launch()?);
                }
                if launches.len() == first {
                    return Err(self.error(format!(
                        "expected `launch <kernel>:` in the repeat block, found {}",
                        self.peek().describe()
                    )));
                }
                self.native_block_end("repeat")?;
                repeat = Some(NativeRepeatDecl {
                    count,
                    first,
                    launches: launches.len() - first,
                    span: begin.to(self.prev_span()),
                });
            } else {
                break;
            }
        }
        // A projecting declaration's launches are its projection's; it may
        // add none of its own.
        if launches.is_empty() && project.is_none() {
            return Err(self.error(format!(
                "expected `launch <kernel>:`, found {}; a native declaration lists `static`, `params`, `elements`, `let`, `where`, `scratch`, then one or more launches",
                self.peek().describe()
            )));
        }
        self.native_block_end("native declaration")?;
        Ok(NativeDecl {
            function,
            target,
            source,
            statics,
            params,
            elements,
            records,
            terms,
            constraint,
            scratch,
            project,
            projected_rows: None,
            projected_segments: None,
            projected_ordered: Vec::new(),
            projected_weights: Vec::new(),
            formation: None,
            launches,
            repeat,
            span: start.to(self.prev_span()),
        })
    }

    /// `scratch NAME bytes (EXPR) [sync] [when CONDITION]`, before its line's end.
    fn native_scratch(&mut self) -> PResult<NativeScratchDecl> {
        let begin = self.bump().span;
        let name = self.binding_name()?;
        if !self.at_word("bytes") {
            return Err(self.error(format!(
                "expected `bytes (<size>)` after the scratch name, found {}",
                self.peek().describe()
            )));
        }
        self.bump();
        self.expect_op(Op::LParen)?;
        let bytes = self.expr()?;
        self.expect_op(Op::RParen)?;
        let sync = self.at_word("sync");
        if sync {
            self.bump();
        }
        let when = self.native_when()?;
        Ok(NativeScratchDecl {
            name,
            bytes,
            sync,
            when,
            operand: None,
            emission: None,
            span: begin.to(self.prev_span()),
        })
    }

    /// A buffer of a projection: a native one (`native_scratch`), then
    /// `operand [rows] [when PAIRS] [formed (COND)] [recipe (EXPR)]` where it
    /// holds a form of an operand of the entry (`ScratchOperandDecl`). An
    /// entry's own buffers hold none: the operator owns every form.
    fn projection_scratch(&mut self) -> PResult<NativeScratchDecl> {
        let mut scratch = self.native_scratch()?;
        if self.at_word("operand") {
            self.bump();
            let rows = self.at_word("rows");
            if rows {
                self.bump();
            }
            let when = self.native_when()?;
            let formed = self.operand_clause("formed")?;
            let recipe = self.operand_clause("recipe")?;
            scratch.operand = Some(ScratchOperandDecl::Declared { rows, when, formed, recipe });
            scratch.span = scratch.span.to(self.prev_span());
        }
        Ok(scratch)
    }

    /// An optional `WORD (CONDITION)` of an operand buffer or of a `project`
    /// line's operand.
    fn operand_clause(&mut self, word: &str) -> PResult<Option<Expr>> {
        if !self.at_word(word) {
            return Ok(None);
        }
        self.bump();
        self.expect_op(Op::LParen)?;
        let condition = self.expr()?;
        self.expect_op(Op::RParen)?;
        Ok(Some(condition))
    }

    /// An optional `normed (WEIGHT, EPSILON)` of an operand.
    fn operand_norm(&mut self) -> PResult<Option<OperandNormDecl>> {
        if !self.at_word("normed") {
            return Ok(None);
        }
        let begin = self.bump().span;
        self.expect_op(Op::LParen)?;
        let weight = self.expect_name()?;
        self.expect_op(Op::Comma)?;
        let epsilon = self.expect_name()?;
        self.expect_op(Op::RParen)?;
        Ok(Some(OperandNormDecl { weight, epsilon, span: begin.to(self.prev_span()) }))
    }

    /// `emits (result N over (ROWS, WIDTH), ..)` of a `project` line.
    fn project_emits(&mut self) -> PResult<Vec<NativeEmitDecl>> {
        self.bump();
        self.expect_op(Op::LParen)?;
        let emits = self.comma_list(|parser| {
            let begin = parser.span();
            let result = match (parser.at_word("result"), parser.peek_at(1).clone()) {
                (true, Tok::Int(ordinal)) => {
                    parser.bump();
                    parser.bump();
                    ordinal
                }
                _ => {
                    return Err(parser.error(format!(
                        "an emitted operand names its result, `result N over (ROWS, WIDTH)`, found {}",
                        parser.peek().describe()
                    )));
                }
            };
            let Some(over) = parser.project_over()? else {
                return Err(parser.error(format!(
                    "expected `over (ROWS, WIDTH)` after `result {result}`, found {}",
                    parser.peek().describe()
                )));
            };
            let norm = parser.operand_norm()?;
            Ok(NativeEmitDecl { result, over, norm, span: begin.to(parser.prev_span()) })
        })?;
        self.expect_op(Op::RParen)?;
        Ok(emits)
    }

    /// An optional `over (ROWS, WIDTH)` of a `project` line.
    fn project_over(&mut self) -> PResult<Option<NativeProjectOver>> {
        if !self.at_word("over") {
            return Ok(None);
        }
        self.bump();
        self.expect_op(Op::LParen)?;
        let rows = self.expr()?;
        self.expect_op(Op::Comma)?;
        let width = self.expr()?;
        self.expect_op(Op::RParen)?;
        Ok(Some(NativeProjectOver { rows, width }))
    }

    /// An optional `for VARIANT | ..`: the projection variants an item
    /// belongs to (none: every one).
    fn variants(&mut self) -> PResult<Vec<Ident>> {
        let mut variants = Vec::new();
        if self.eat_kw(Kw::For) {
            variants.push(self.expect_name()?);
            while self.eat_op(Op::Pipe) {
                variants.push(self.expect_name()?);
            }
        }
        Ok(variants)
    }

    fn gated<T>(&mut self, item: impl FnOnce(&mut Self) -> PResult<T>) -> PResult<Gated<T>> {
        let item = item(self)?;
        let variants = self.variants()?;
        Ok(Gated { item, variants })
    }

    /// `projection NAME for TARGET:` and its indented body
    /// ([`ProjectionDecl`]).
    fn projection_decl(&mut self) -> PResult<ProjectionDecl> {
        let start = self.bump().span;
        let name = self.expect_name()?;
        self.expect_kw(Kw::For)?;
        let target = self.expect_name()?;
        self.expect_op(Op::Colon)?;
        self.native_block_start("projection")?;
        let mut terms = Vec::new();
        while matches!(self.peek(), Tok::Kw(Kw::Let)) {
            terms.push(self.gated(|parser| {
                let begin = parser.bump().span;
                let name = parser.binding_name()?;
                parser.expect_op(Op::Assign)?;
                let value = parser.expr()?;
                Ok(NativeTermDecl {
                    name,
                    value,
                    span: begin.to(parser.prev_span()),
                })
            })?);
            self.expect_newline()?;
        }
        let mut params = Vec::new();
        if self.at_word("params") {
            self.bump();
            self.expect_op(Op::LParen)?;
            params = self.comma_list(|parser| parser.gated(Self::native_param))?;
            self.expect_op(Op::RParen)?;
            self.expect_newline()?;
        }
        let mut constraints = Vec::new();
        while self.eat_kw(Kw::Where) {
            constraints.push(self.gated(Self::expr)?);
            self.expect_newline()?;
        }
        let mut scratch = Vec::new();
        loop {
            if self.at_word("scratch") {
                scratch.push(ProjectionScratchDecl::One(self.gated(Self::projection_scratch)?));
                self.expect_newline()?;
            } else if self.at_word("each") {
                self.bump();
                let formal = self.expect_name()?;
                if formal.name != "W" {
                    return Err(Diagnostic::with_rule(
                        crate::checked::DiagnosticRule::Syntax,
                        formal.span,
                        format!("`each` ranges over the weights, `W`, not `{}`", formal.name),
                    ));
                }
                self.expect_op(Op::Colon)?;
                self.native_block_start("each")?;
                let mut each = Vec::new();
                while self.at_word("scratch") {
                    each.push(self.gated(Self::projection_scratch)?);
                    self.expect_newline()?;
                }
                if each.is_empty() {
                    return Err(self.error(format!(
                        "expected `scratch` in the `each W` block, found {}",
                        self.peek().describe()
                    )));
                }
                self.native_block_end("each")?;
                scratch.push(ProjectionScratchDecl::Each(each));
            } else {
                break;
            }
        }
        let mut launches = Vec::new();
        while self.at_word("launch") {
            launches.push(self.launch(true)?);
        }
        let mut mappings = Vec::new();
        while self.at_word("mapping") {
            let begin = self.bump().span;
            let name = self.expect_name()?;
            self.expect_op(Op::Colon)?;
            self.native_block_start("mapping")?;
            let mut restated = Vec::new();
            while self.at_word("restate") {
                self.bump();
                let entry_wide = self.at_word("arithmetic")
                    || self.at_word("form")
                    || matches!(self.peek_at(1), Tok::Kw(Kw::In));
                let launch = if entry_wide { None } else { Some(self.expect_name()?) };
                let param = self.native_param()?;
                restated.push(NativeRestateDecl { launch, param });
                self.expect_newline()?;
            }
            if restated.is_empty() {
                return Err(self.error(format!(
                    "expected `restate` in the `mapping {}` block, found {}",
                    name.name,
                    self.peek().describe()
                )));
            }
            self.native_block_end("mapping")?;
            mappings.push(ProjectionMapping { name, restated, span: begin.to(self.prev_span()) });
        }
        self.native_block_end("projection")?;
        Ok(ProjectionDecl {
            name,
            target,
            terms,
            params,
            constraints,
            scratch,
            launches,
            mappings,
            span: start.to(self.prev_span()),
        })
    }

    fn native_block_start(&mut self, what: &str) -> PResult<()> {
        self.expect_newline()?;
        if !matches!(self.peek(), Tok::Indent) {
            return Err(self.error(format!("expected an indented {what} body")));
        }
        self.bump();
        Ok(())
    }

    fn native_block_end(&mut self, what: &str) -> PResult<()> {
        match self.peek() {
            Tok::Dedent => {
                self.bump();
                Ok(())
            }
            Tok::Eof => Ok(()),
            other => Err(self.error(format!("unexpected {} in {what}", other.describe()))),
        }
    }

    /// `EXPR`, `least where CONDITION` or `greatest where CONDITION`.
    fn native_default(&mut self) -> PResult<NativeDefaultDecl> {
        if self.at_word("least") || self.at_word("greatest") {
            let least = self.at_word("least");
            self.bump();
            self.expect_kw(Kw::Where)?;
            let condition = self.expr()?;
            if least {
                Ok(NativeDefaultDecl::Least(condition))
            } else {
                Ok(NativeDefaultDecl::Greatest(condition))
            }
        } else {
            Ok(NativeDefaultDecl::Value(self.expr()?))
        }
    }

    /// `[arithmetic] [form] NAME in [V, ..] default DEFAULT [reference DEFAULT]`,
    /// each default/reference `EXPR`, `least where CONDITION` or `greatest where CONDITION`.
    fn native_param(&mut self) -> PResult<NativeParamDecl> {
        let begin = self.span();
        let mut arithmetic = false;
        let mut form = false;
        loop {
            if self.at_word("arithmetic") && !arithmetic {
                self.bump();
                arithmetic = true;
            } else if self.at_word("form") && !form {
                self.bump();
                form = true;
            } else {
                break;
            }
        }
        let name = self.binding_name()?;
        self.expect_kw(Kw::In)?;
        self.expect_op(Op::LBracket)?;
        let values = self.comma_list(|parser| match parser.peek().clone() {
            Tok::Int(value) => {
                parser.bump();
                Ok(value)
            }
            other => Err(parser.error(format!(
                "a native parameter domain lists integer literals, found {}",
                other.describe()
            ))),
        })?;
        self.expect_op(Op::RBracket)?;
        if !self.at_word("default") {
            return Err(self.error(format!(
                "expected `default` after the values of `{}`: every native parameter states its default (`default EXPR`, `default least where CONDITION` or `default greatest where CONDITION`), found {}",
                name.name,
                self.peek().describe()
            )));
        }
        self.bump();
        let default = self.native_default()?;
        let reference = if self.at_word("reference") {
            self.bump();
            Some(self.native_default()?)
        } else {
            None
        };
        Ok(NativeParamDecl {
            name,
            arithmetic,
            form,
            values,
            default,
            reference,
            span: begin.to(self.prev_span()),
        })
    }

    /// `NAME in [DTYPE, ..]`
    fn native_elements(&mut self) -> PResult<NativeElementsDecl> {
        let begin = self.span();
        let name = self.expect_name()?;
        self.expect_kw(Kw::In)?;
        self.expect_op(Op::LBracket)?;
        let dtypes = self.comma_list(Self::expect_name)?;
        self.expect_op(Op::RBracket)?;
        Ok(NativeElementsDecl {
            name,
            dtypes,
            span: begin.to(self.prev_span()),
        })
    }

    /// A record port: `NAME` (a parameter) or `result N`.
    fn native_record(&mut self) -> PResult<NativeRecordDecl> {
        let name = self.expect_name()?;
        match (name.name.as_str(), self.peek().clone()) {
            ("result", Tok::Int(ordinal)) => {
                self.bump();
                Ok(NativeRecordDecl::Result {
                    ordinal,
                    span: name.span.to(self.prev_span()),
                })
            }
            _ => Ok(NativeRecordDecl::Parameter(name)),
        }
    }

    /// An optional `when CONDITION` (`when` is a contextual word).
    fn native_when(&mut self) -> PResult<Option<Expr>> {
        if !self.at_word("when") {
            return Ok(None);
        }
        self.bump();
        Ok(Some(self.expr()?))
    }

    /// `launch KERNEL [before LAUNCH] [resident (BARRIER)] [when CONDITION]:`
    /// followed by its indented geometry.
    fn native_launch(&mut self) -> PResult<NativeLaunchDecl> {
        Ok(self.launch(false)?.launch)
    }

    /// A native launch or (`projection`) a projection's: `launch NAME [for
    /// VARIANT] [when CONDITION]:`, its parameters each `[for VARIANT]`.
    fn launch(&mut self, projection: bool) -> PResult<ProjectionLaunchDecl> {
        let begin = self.bump().span;
        let kernel = self.expect_name()?;
        let variants = if projection { self.variants()? } else { Vec::new() };
        let before = if !projection && self.at_word("before") {
            self.bump();
            Some(self.expect_name()?)
        } else {
            None
        };
        let replaces = if !projection && before.is_none() && self.at_word("replaces") {
            self.bump();
            Some(self.expect_name()?)
        } else {
            None
        };
        let resident = if self.at_word("resident") {
            self.bump();
            self.expect_op(Op::LParen)?;
            let barrier = self.expect_name()?;
            self.expect_op(Op::RParen)?;
            Some(barrier)
        } else {
            None
        };
        let when = self.native_when()?;
        self.expect_op(Op::Colon)?;
        self.native_block_start("launch")?;
        let mut params = Vec::new();
        let mut param_variants = Vec::new();
        if self.at_word("params") {
            self.bump();
            self.expect_op(Op::LParen)?;
            for param in self.comma_list(|parser| {
                let param = parser.native_param()?;
                let variants = if projection { parser.variants()? } else { Vec::new() };
                Ok((param, variants))
            })? {
                params.push(param.0);
                param_variants.push(param.1);
            }
            self.expect_op(Op::RParen)?;
            self.expect_newline()?;
        }
        let mut constraint = None;
        if self.eat_kw(Kw::Where) {
            constraint = Some(self.expr()?);
            self.expect_newline()?;
        }
        let reads = if self.at_word("reads") {
            self.bump();
            self.expect_op(Op::LParen)?;
            let reads = self.comma_list(Self::expect_name)?;
            self.expect_op(Op::RParen)?;
            self.expect_newline()?;
            reads
        } else {
            Vec::new()
        };
        let alike = if self.at_word("alike") {
            self.bump();
            self.expect_op(Op::LParen)?;
            let alike = self.expect_name()?;
            self.expect_op(Op::RParen)?;
            self.expect_newline()?;
            Some(alike)
        } else {
            None
        };
        let staging = if self.at_word("staging") {
            self.bump();
            self.expect_newline()?;
            true
        } else {
            false
        };
        let records = if self.at_word("records") {
            self.bump();
            self.expect_op(Op::LParen)?;
            let records = self.comma_list(Self::native_record)?;
            self.expect_op(Op::RParen)?;
            self.expect_newline()?;
            Some(records)
        } else {
            None
        };
        let threadgroups = self.native_launch_property("threadgroups")?;
        self.expect_newline()?;
        let grid = if self.at_word("grid") {
            self.bump();
            self.expect_op(Op::LParen)?;
            let grid = self.expect_name()?;
            self.expect_op(Op::RParen)?;
            self.expect_newline()?;
            Some(grid)
        } else {
            None
        };
        let conditions = self.native_conditions()?;
        let threads_per_threadgroup = self.native_launch_property("threads_per_threadgroup")?;
        self.expect_newline()?;
        let shared_bytes = if self.at_word("shared_bytes") {
            self.bump();
            self.expect_op(Op::LParen)?;
            let bytes = self.expr()?;
            self.expect_op(Op::RParen)?;
            self.expect_newline()?;
            Some(bytes)
        } else {
            None
        };
        self.native_block_end("launch")?;
        let launch = NativeLaunchDecl {
            kernel,
            before,
            replaces,
            resident,
            when,
            params,
            constraint,
            reads,
            alike,
            staging,
            records,
            threadgroups,
            grid,
            conditions,
            threads_per_threadgroup,
            shared_bytes,
            span: begin.to(self.prev_span()),
        };
        Ok(ProjectionLaunchDecl {
            launch,
            variants,
            param_variants,
        })
    }

    /// The `if (WORD)` and `unless (WORD)` lines at the cursor, a launch's or
    /// a `project` line's.
    fn native_conditions(&mut self) -> PResult<Vec<NativeConditionDecl>> {
        let mut conditions = Vec::new();
        loop {
            let encoded = if self.at_kw(Kw::If) {
                Encoded::WhileSet
            } else if self.at_word("unless") {
                Encoded::WhileClear
            } else {
                return Ok(conditions);
            };
            self.bump();
            self.expect_op(Op::LParen)?;
            let word = self.expect_name()?;
            let index = if self.eat_op(Op::LBracket) {
                let index = self.expr()?;
                self.expect_op(Op::RBracket)?;
                Some(index)
            } else {
                None
            };
            self.expect_op(Op::RParen)?;
            self.expect_newline()?;
            conditions.push(NativeConditionDecl { encoded, word, index });
        }
    }

    fn native_launch_property(&mut self, expected: &str) -> PResult<[Expr; 3]> {
        if !self.at_word(expected) {
            return Err(self.error(format!(
                "expected `{expected} (x, y, z)`, found {}",
                self.peek().describe()
            )));
        }
        self.bump();
        self.expect_op(Op::LParen)?;
        let x = self.expr()?;
        self.expect_op(Op::Comma)?;
        let y = self.expr()?;
        self.expect_op(Op::Comma)?;
        let z = self.expr()?;
        self.expect_op(Op::RParen)?;
        Ok([x, y, z])
    }

    /// A header may continue on one deeper-indented line (and further lines at that
    /// indentation) starting with `->`, `for`, `requires` or `where`. The
    /// `Indent` consumed here is closed by `body` or `end_header`.
    fn continue_header(&mut self, continued: &mut bool, lower: bool) {
        if !matches!(self.peek(), Tok::Newline) {
            return;
        }
        let skip = if *continued {
            1
        } else if matches!(self.peek_at(1), Tok::Indent) {
            2
        } else {
            return;
        };
        let continues = match self.peek_at(skip) {
            Tok::Op(Op::Arrow) | Tok::Kw(Kw::Requires) | Tok::Kw(Kw::Where) => true,
            Tok::Kw(Kw::For) => lower,
            _ => false,
        };
        if continues {
            self.pos += skip;
            *continued = true;
        }
    }

    /// `[Shape, ..](params) [-> type]`; predicates are filled by the caller.
    fn signature(&mut self, continued: &mut bool, lower: bool) -> PResult<Signature> {
        let mut shape = Vec::new();
        if self.eat_op(Op::LBracket) {
            shape = self.comma_list(Self::binding_name)?;
            self.expect_op(Op::RBracket)?;
        }
        self.expect_op(Op::LParen)?;
        let mut params = Vec::new();
        while !self.at_op(Op::RParen) {
            params.push(self.param()?);
            if !self.eat_op(Op::Comma) {
                break;
            }
        }
        self.expect_op(Op::RParen)?;
        self.continue_header(continued, lower);
        let mut result = None;
        if self.eat_op(Op::Arrow) {
            let ty = self.type_expr()?;
            // `-> void` and an absent result are the same signature.
            if ty.kind != TypeKind::Void {
                result = Some(ty);
            }
        }
        Ok(Signature {
            shape,
            params,
            result,
            predicates: Vec::new(),
        })
    }

    fn where_clause(&mut self, continued: &mut bool, lower: bool) -> PResult<Vec<Expr>> {
        self.continue_header(continued, lower);
        let mut predicates = Vec::new();
        if self.eat_kw(Kw::Where) {
            conjuncts(self.expr()?, &mut predicates);
        }
        Ok(predicates)
    }

    fn requires_clause(&mut self, continued: &mut bool) -> PResult<Vec<CapabilityPath>> {
        self.continue_header(continued, true);
        if !self.eat_kw(Kw::Requires) {
            return Ok(Vec::new());
        }
        self.comma_list(|parser| {
            let backend = parser.expect_name()?;
            parser.expect_op(Op::Dot)?;
            let capability = parser.expect_name()?;
            let span = backend.span.to(capability.span);
            Ok(CapabilityPath {
                backend,
                capability,
                span,
            })
        })
    }

    fn param(&mut self) -> PResult<Param> {
        let name = self.binding_name()?;
        self.expect_op(Op::Colon)?;
        let ty = self.type_expr()?;
        Ok(Param { name, ty })
    }

    fn type_expr(&mut self) -> PResult<TypeExpr> {
        let start = self.span();
        let kind = match self.peek().clone() {
            Tok::Op(Op::Amp) => {
                self.bump();
                // `host`, `await` and `slab` are contextual: after `&`, only
                // `mut` or `tensor` could follow otherwise.
                let qualifier = ["host", "await", "slab"]
                    .into_iter()
                    .find(|word| self.at_word(word));
                if qualifier.is_some() {
                    self.bump();
                }
                let mutable = self.eat_kw(Kw::Mut);
                let tensor = self.expect_name()?;
                if tensor.name != "tensor" || !self.at_op(Op::LBracket) {
                    return Err(Diagnostic::with_rule(
                        DiagnosticRule::Syntax,
                        tensor.span,
                        "a borrow type is `&tensor[...] T` or `&mut tensor[...] T`, optionally qualified `&host`, `&await` or `&slab`",
                    ));
                }
                self.shaped(match (qualifier, mutable) {
                    (Some("host"), write) => ShapedHead::HostTensor { write },
                    (Some("await"), write) => ShapedHead::AwaitTensor { write },
                    (Some("slab"), write) => ShapedHead::SlabTensor { write },
                    (Some(_), _) => unreachable!("a borrow qualifier is one of its words"),
                    (None, true) => ShapedHead::MutTensor,
                    (None, false) => ShapedHead::SharedTensor,
                })?
            }
            Tok::Kw(Kw::Void) => {
                self.bump();
                TypeKind::Void
            }
            Tok::Op(Op::LParen) => {
                self.bump();
                let mut items = self.comma_list(|parser| parser.nested(Self::type_expr))?;
                self.expect_op(Op::RParen)?;
                if items.len() == 1 {
                    return Ok(items.remove(0));
                }
                TypeKind::Tuple(items)
            }
            Tok::Name(word) => {
                let name = self.expect_name()?;
                match self.peek() {
                    Tok::Op(Op::LBracket) if word == "tensor" => self.shaped(ShapedHead::Tensor)?,
                    Tok::Op(Op::LBracket) if word == "index" => {
                        self.bump();
                        let bound = self.expr()?;
                        self.expect_op(Op::RBracket)?;
                        TypeKind::Index(Box::new(bound))
                    }
                    Tok::Op(Op::LBracket) if word == "range" => {
                        self.bump();
                        let bound = self.expr()?;
                        self.expect_op(Op::RBracket)?;
                        TypeKind::Range(Box::new(bound))
                    }
                    Tok::Op(Op::LBracket) => {
                        return Err(self.error(format!(
                            "`{word}` takes no shape; the shaped type is `tensor`"
                        )));
                    }
                    Tok::Op(Op::Dot) => {
                        return Err(Diagnostic::with_rule(
                            DiagnosticRule::Syntax,
                            name.span,
                            "backend-native types are compiler-internal and cannot appear in source",
                        ));
                    }
                    _ => TypeKind::Scalar(name),
                }
            }
            other => return Err(self.error(format!("expected a type, found {}", other.describe()))),
        };
        Ok(TypeExpr {
            kind,
            span: start.to(self.prev_span()),
        })
    }

    /// `[shape] elem` after a shaped head.
    fn shaped(&mut self, head: ShapedHead) -> PResult<TypeKind> {
        let (shape, elem) = self.shape_and_elem()?;
        Ok(TypeKind::Shaped { head, shape, elem })
    }

    fn shape_and_elem(&mut self) -> PResult<(Vec<Expr>, Ident)> {
        self.expect_op(Op::LBracket)?;
        let shape = self.comma_list(Self::expr)?;
        self.expect_op(Op::RBracket)?;
        if !matches!(self.peek(), Tok::Name(_)) {
            return Err(self.error(format!(
                "expected an element type after the shape, found {}",
                self.peek().describe()
            )));
        }
        Ok((shape, self.expect_name()?))
    }

    // ---- blocks ----

    /// A block after `:`. Either an indented suite or simple statements on the same line.
    fn block(&mut self) -> PResult<Block> {
        if matches!(self.peek(), Tok::Newline) {
            self.bump();
            if !matches!(self.peek(), Tok::Indent) {
                return Err(self.error("expected an indented block".into()));
            }
            self.bump();
            return self.suite();
        }
        let start = self.span();
        let mut stmts = Vec::new();
        self.simple_statements(&mut stmts)?;
        Ok(Block {
            stmts,
            span: start.to(self.prev_span()),
        })
    }

    /// Statement lines up to and including the `Dedent` closing an already-open `Indent`.
    fn suite(&mut self) -> PResult<Block> {
        let start = self.span();
        let mut stmts = Vec::new();
        loop {
            match self.peek() {
                Tok::Newline => {
                    self.bump();
                }
                Tok::Dedent | Tok::Eof => break,
                _ => self.statement_line(&mut stmts)?,
            }
        }
        if stmts.is_empty() {
            return Err(self.error("expected a statement".into()));
        }
        let span = start.to(self.prev_span());
        if matches!(self.peek(), Tok::Dedent) {
            self.bump();
        }
        Ok(Block { stmts, span })
    }

    /// A declaration body after the header's `:`. A continued header already opened the
    /// block, so the body carries on at the continuation's indentation.
    fn body(&mut self, continued: bool) -> PResult<Block> {
        if continued {
            self.suite()
        } else {
            self.block()
        }
    }

    // ---- statements ----

    fn statement_line(&mut self, out: &mut Vec<Stmt>) -> PResult<()> {
        let start = self.span();
        let kind = match self.peek() {
            Tok::Kw(Kw::For) => {
                self.bump();
                self.nested(|parser| parser.logical_for(false))?
            }
            Tok::Kw(Kw::Parallel) if self.peek_at(1) == &Tok::Kw(Kw::For) => {
                self.bump();
                self.bump();
                self.nested(|parser| parser.logical_for(true))?
            }
            Tok::Kw(Kw::If) => self.nested(Self::if_stmt)?,
            Tok::Kw(Kw::Else) => return Err(self.error("`else` without a matching `if`".into())),
            Tok::Indent => return Err(self.error("unexpected indentation".into())),
            _ => return self.simple_statements(out),
        };
        out.push(Stmt {
            kind,
            span: start.to(self.prev_span()),
        });
        Ok(())
    }

    /// Parse the common tail of ordered `for` and independent `parallel for`.
    fn logical_for(&mut self, parallel: bool) -> PResult<StmtKind> {
        let targets = self.comma_list(Self::binding_name)?;
        self.expect_kw(Kw::In)?;
        let iter = self.expr()?;
        self.expect_op(Op::Colon)?;
        Ok(StmtKind::For {
            parallel,
            targets,
            iter,
            body: self.block()?,
        })
    }

    /// At `if`. `else if` nests an `if` as the only statement of the `else` block.
    fn if_stmt(&mut self) -> PResult<StmtKind> {
        self.expect_kw(Kw::If)?;
        let cond = self.expr()?;
        self.expect_op(Op::Colon)?;
        let then = self.block()?;
        let mut els = None;
        if self.eat_kw(Kw::Else) {
            els = Some(if self.at_kw(Kw::If) {
                let start = self.span();
                let kind = self.nested(Self::if_stmt)?;
                let span = start.to(self.prev_span());
                Block {
                    stmts: vec![Stmt { kind, span }],
                    span,
                }
            } else {
                self.expect_op(Op::Colon)?;
                self.block()?
            });
        }
        Ok(StmtKind::If { cond, then, els })
    }

    /// `a`, `a, b`, `(a, b)`, nested.
    fn pattern(&mut self) -> PResult<Pattern> {
        let mut items = self.comma_list(Self::pattern_atom)?;
        Ok(if items.len() == 1 {
            items.remove(0)
        } else {
            Pattern::Tuple(items)
        })
    }

    fn pattern_atom(&mut self) -> PResult<Pattern> {
        if self.eat_op(Op::LParen) {
            let inner = self.nested(Self::pattern)?;
            self.expect_op(Op::RParen)?;
            return Ok(inner);
        }
        Ok(Pattern::Name(self.binding_name()?))
    }

    /// `simple (";" simple)* NEWLINE`. A statement whose value is a region ends its own line.
    fn simple_statements(&mut self, out: &mut Vec<Stmt>) -> PResult<()> {
        loop {
            let (stmt, ended) = self.simple_statement()?;
            out.push(stmt);
            if ended {
                return Ok(());
            }
            if !self.eat_op(Op::Semi) || self.at_line_end() {
                break;
            }
        }
        self.expect_newline()
    }

    /// The statement and whether a region value already consumed the end of its line.
    fn simple_statement(&mut self) -> PResult<(Stmt, bool)> {
        self.nested(Self::open_simple_statement)
    }

    /// [`Parser::simple_statement`], open on the parse's path.
    fn open_simple_statement(&mut self) -> PResult<(Stmt, bool)> {
        let start = self.span();
        let mut ended = false;
        let kind = match self.peek() {
            Tok::Kw(Kw::Let) => {
                self.bump();
                let mutable = self.eat_kw(Kw::Mut);
                let pattern = self.pattern()?;
                self.expect_op(Op::Assign)?;
                let value = self.value(&mut ended)?;
                StmtKind::Let {
                    mutable,
                    pattern,
                    value,
                }
            }
            Tok::Kw(Kw::Return) => {
                self.bump();
                let values = if self.at_line_end() || self.at_op(Op::Semi) {
                    Vec::new()
                } else {
                    self.comma_list(Self::expr)?
                };
                StmtKind::Return(values)
            }
            _ => {
                let target = self.expr()?;
                let op = match self.peek() {
                    Tok::Op(Op::Assign) => Some(AssignOp::Assign),
                    Tok::Op(Op::PlusAssign) => Some(AssignOp::Add),
                    Tok::Op(Op::MinusAssign) => Some(AssignOp::Sub),
                    Tok::Op(Op::StarAssign) => Some(AssignOp::Mul),
                    _ => None,
                };
                match op {
                    Some(op) => {
                        if !is_place(&target) {
                            return Err(Diagnostic::with_rule(
                                DiagnosticRule::Syntax,
                                target.span,
                                "cannot assign to this expression; a target is a name, an indexed place or a tuple of them",
                            ));
                        }
                        self.bump();
                        StmtKind::Assign {
                            target,
                            op,
                            value: self.expr()?,
                        }
                    }
                    None => StmtKind::Expr(target),
                }
            }
        };
        Ok((
            Stmt {
                kind,
                span: start.to(self.prev_span()),
            },
            ended,
        ))
    }

    /// The value of `let`: an expression.
    fn value(&mut self, ended: &mut bool) -> PResult<Expr> {
        *ended = false;
        self.expr()
    }

    // ---- expressions ----

    /// An expression, refused where it nests, under what is open above it,
    /// past [`MAX_NESTING`].
    fn expr(&mut self) -> PResult<Expr> {
        let expr = self.nested(|parser| parser.expr_bp(0))?;
        if self.open + nesting(&expr) > MAX_NESTING {
            return Err(self.too_deep(expr.span));
        }
        Ok(expr)
    }

    fn expr_bp(&mut self, min_bp: u8) -> PResult<Expr> {
        let mut lhs = self.unary()?;
        loop {
            let op = binary_op(self.peek());
            let bp = match op {
                Some(op) => binary_bp(op),
                None if self.at_op(Op::DotDot) => RANGE_BP,
                None => break,
            };
            if bp <= min_bp {
                break;
            }
            self.bump();
            let rhs = self.expr_bp(bp)?;
            let span = lhs.span.to(rhs.span);
            let kind = match op {
                Some(op) => ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                None => {
                    if self.at_op(Op::DotDot) {
                        return Err(self.error("`..` does not chain; a domain is `lo..hi`".into()));
                    }
                    ExprKind::Range {
                        lo: Box::new(lhs),
                        hi: Box::new(rhs),
                    }
                }
            };
            lhs = Expr { kind, span };
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> PResult<Expr> {
        let (op, bp) = match self.peek() {
            Tok::Op(Op::Minus) => (UnaryOp::Neg, UNARY_BP),
            Tok::Op(Op::Tilde) => (UnaryOp::BitNot, UNARY_BP),
            Tok::Kw(Kw::Not) => (UnaryOp::Not, NOT_BP),
            _ => return self.postfix(),
        };
        let start = self.bump().span;
        let expr = self.nested(|parser| parser.expr_bp(bp - 1))?;
        let span = start.to(expr.span);
        Ok(Expr {
            kind: ExprKind::Unary {
                op,
                expr: Box::new(expr),
            },
            span,
        })
    }

    fn postfix(&mut self) -> PResult<Expr> {
        let mut e = self.primary()?;
        loop {
            let start = e.span;
            let kind = match self.peek() {
                // A constant function's call is its body at the arguments.
                Tok::Op(Op::LParen)
                    if matches!(&e.kind, ExprKind::Name(name) if self.functions.contains_key(&name.name)) =>
                {
                    let ExprKind::Name(name) = &e.kind else { unreachable!("the guard matched a name") };
                    let function = self.functions[&name.name].clone();
                    let args = self.args()?;
                    let span = start.to(self.prev_span());
                    if args.len() != function.parameters().len() || args.iter().any(|arg| arg.name.is_some()) {
                        return Err(Diagnostic::with_rule(
                            DiagnosticRule::Resolution,
                            span,
                            format!(
                                "`{}` takes {} positional arguments ({})",
                                function.name(),
                                function.parameters().len(),
                                function.parameters().join(", ")
                            ),
                        ));
                    }
                    let arguments = args.into_iter().map(|arg| arg.value).collect::<Vec<_>>();
                    e = called(function.body(), function.parameters(), &arguments, span);
                    continue;
                }
                Tok::Op(Op::LParen) => ExprKind::Call {
                    callee: Box::new(e),
                    bindings: Vec::new(),
                    args: self.args()?,
                },
                Tok::Op(Op::LBracket)
                    if matches!(self.peek_at(1), Tok::Name(_))
                        && matches!(self.peek_at(2), Tok::Op(Op::Assign)) =>
                {
                    // Shape bindings on a call: `f[R = 64, S = 192](...)`.
                    self.bump();
                    let bindings = self.comma_list(|p| {
                        let param = p.expect_name()?;
                        p.expect_op(Op::Assign)?;
                        Ok((param, p.expr()?))
                    })?;
                    self.expect_op(Op::RBracket)?;
                    if !self.at_op(Op::LParen) {
                        return Err(self.error(format!(
                            "expected call arguments after shape bindings, found {}",
                            self.peek().describe()
                        )));
                    }
                    ExprKind::Call {
                        callee: Box::new(e),
                        bindings,
                        args: self.args()?,
                    }
                }
                Tok::Op(Op::LBracket) => {
                    self.bump();
                    let indices = self.comma_list(Self::index)?;
                    self.expect_op(Op::RBracket)?;
                    ExprKind::Index {
                        base: Box::new(e),
                        indices,
                    }
                }
                Tok::Op(Op::Dot) => {
                    self.bump();
                    ExprKind::Attr {
                        base: Box::new(e),
                        name: self.expect_name()?,
                    }
                }
                _ => return Ok(e),
            };
            e = Expr {
                kind,
                span: start.to(self.prev_span()),
            };
        }
    }

    /// At `(`: `(arg, name=value, ..)` with an optional trailing comma.
    fn args(&mut self) -> PResult<Vec<Arg>> {
        self.expect_op(Op::LParen)?;
        let mut args = Vec::new();
        while !self.at_op(Op::RParen) {
            let name = match (self.peek(), self.peek_at(1)) {
                (Tok::Name(_), Tok::Op(Op::Assign)) => {
                    let name = self.expect_name()?;
                    self.bump();
                    Some(name)
                }
                _ => None,
            };
            args.push(Arg {
                name,
                value: self.expr()?,
            });
            if !self.eat_op(Op::Comma) {
                break;
            }
        }
        self.expect_op(Op::RParen)?;
        Ok(args)
    }

    /// `expr`, `:`, `lo:`, `:hi`, `lo:hi`
    fn index(&mut self) -> PResult<Index> {
        let start = if self.at_op(Op::Colon) {
            None
        } else {
            Some(self.expr()?)
        };
        if self.eat_op(Op::Colon) {
            let end = if matches!(self.peek(), Tok::Op(Op::Comma | Op::RBracket)) {
                None
            } else {
                Some(self.expr()?)
            };
            return Ok(Index::Slice { start, end });
        }
        match start {
            Some(e) => Ok(Index::Expr(e)),
            None => Err(self.error(format!(
                "expected an index, found {}",
                self.peek().describe()
            ))),
        }
    }

    fn primary(&mut self) -> PResult<Expr> {
        let span = self.span();
        let kind = match self.peek().clone() {
            Tok::Int(v) => ExprKind::Int(v),
            Tok::Float(v) => ExprKind::Float(v),
            Tok::Kw(Kw::Inf) => ExprKind::Inf,
            Tok::Kw(Kw::True) => ExprKind::Bool(true),
            Tok::Kw(Kw::False) => ExprKind::Bool(false),
            Tok::Name(name) if name == "tensor" => {
                self.bump();
                let (shape, elem) = self.shape_and_elem()?;
                return Ok(Expr {
                    kind: ExprKind::Tensor { shape, elem },
                    span: span.to(self.prev_span()),
                });
            }
            // A module constant is its integer literal.
            Tok::Name(name) => match self.constants.get(&name) {
                Some(value) => ExprKind::Int(*value),
                None => ExprKind::Name(Ident { name, span }),
            },
            Tok::Op(Op::LParen) => {
                self.bump();
                if self.at_op(Op::RParen) {
                    return Err(self.error(
                        "expected an expression, found `)`; there is no empty tuple".into(),
                    ));
                }
                let first = self.expr()?;
                if self.eat_op(Op::RParen) {
                    return Ok(first);
                }
                let mut items = vec![first];
                while self.eat_op(Op::Comma) {
                    if self.at_op(Op::RParen) {
                        break;
                    }
                    items.push(self.expr()?);
                }
                let end = self.expect_op(Op::RParen)?;
                return Ok(Expr {
                    kind: ExprKind::Tuple(items),
                    span: span.to(end),
                });
            }
            other => {
                return Err(self.error(format!(
                    "expected an expression, found {}",
                    other.describe()
                )));
            }
        };
        self.bump();
        Ok(Expr { kind, span })
    }
}
