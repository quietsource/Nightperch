//! Protocol-neutral generation output: the semantic event stream every
//! protocol frames, terminal execution facts, and the journal that assembles
//! non-streaming output from exactly the same events.
use super::request::ToolCall;
use serde_json::{Map, Value};

/// Semantic output in publication order. A stream starts once, then moves
/// through reasoning, text and tool calls without returning to an earlier phase.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputEvent {
    Started,
    ReasoningDelta(String),
    TextDelta(String),
    ToolCallStarted {
        index: usize,
        /// Unique across responses: see [`tool_call_id`].
        id: String,
        name: String,
    },
    ToolInputDelta {
        index: usize,
        fragment: String,
    },
    ToolCallFinished {
        index: usize,
    },
}

/// A published tool call's identity. Clients key tool calls and results by
/// ID across a whole conversation, so an ID repeated in a later response names
/// the earlier call. The ID the model wrote is kept verbatim, since its
/// template renders it back in history; otherwise the call gets a fresh random
/// one.
pub fn tool_call_id(written: Option<String>) -> Result<String, String> {
    if let Some(id) = written {
        return Ok(id);
    }
    let mut bytes = [0_u8; 16];
    getrandom::fill(&mut bytes)
        .map_err(|error| format!("tool call ID randomness is unavailable: {error}"))?;
    Ok(format!(
        "call_{}",
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    ))
}

/// Request progress before output: host preparation, engine admission,
/// prompt processing, then generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Preparing,
    Queued,
    Prefill {
        completed_tokens: u64,
        total_tokens: u64,
        cached_tokens: u64,
    },
    Generating,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Termination {
    Natural,
    StopSequence(String),
    OutputLimit,
    ToolCalls,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub cached_input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_output_tokens: u64,
}

/// Request timing. Prompt and decode durations are engine-measured physical
/// work at completion; progressive snapshots report host-observed elapsed
/// time. Draft counters are present only when a speculative method ran.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GenerationTimings {
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub time_to_first_token_ms: f64,
    pub sampler_ms: f64,
    pub parser_ms: f64,
    pub draft_tokens: u64,
    pub accepted_draft_tokens: u64,
}

/// Cumulative request progress attached to output when per-token timings are
/// requested.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TimingSnapshot {
    pub cached_prompt_tokens: u64,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub timings: GenerationTimings,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Completion {
    pub usage: TokenUsage,
    pub termination: Termination,
    pub timings: GenerationTimings,
}

impl Completion {
    pub fn snapshot(&self) -> TimingSnapshot {
        TimingSnapshot {
            cached_prompt_tokens: self.usage.cached_input_tokens,
            prompt_tokens: self.usage.input_tokens,
            generated_tokens: self.usage.output_tokens,
            timings: self.timings,
        }
    }
}

/// Aggregate output built only by [`OutputJournal`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Output {
    pub reasoning: Option<String>,
    pub text: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JournalError {
    DuplicateStart,
    NotStarted,
    PhaseRegression,
    UnexpectedToolIndex { index: usize },
    ToolCallNotOpen { index: usize },
    ToolCallAlreadyOpen,
    InvalidToolInput { index: usize, message: String },
    OpenToolCall,
    MissingStart,
}

impl std::fmt::Display for JournalError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateStart => formatter.write_str("output stream started more than once"),
            Self::NotStarted => formatter.write_str("output event arrived before stream start"),
            Self::PhaseRegression => {
                formatter.write_str("output stream returned to an earlier semantic phase")
            }
            Self::UnexpectedToolIndex { index } => {
                write!(formatter, "tool call index {index} is not the next ordered call")
            }
            Self::ToolCallNotOpen { index } => write!(formatter, "tool call index {index} is not open"),
            Self::ToolCallAlreadyOpen => formatter.write_str("another tool call is already open"),
            Self::InvalidToolInput { index, message } => write!(
                formatter,
                "tool input for call index {index} is not a JSON object: {message}"
            ),
            Self::OpenToolCall => formatter.write_str("output stream terminated with an open tool call"),
            Self::MissingStart => formatter.write_str("output stream terminated before it started"),
        }
    }
}

impl std::error::Error for JournalError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Phase {
    Start,
    Reasoning,
    Text,
    Tools,
}

#[derive(Debug)]
struct OpenCall {
    id: String,
    name: String,
    input: String,
}

#[derive(Debug)]
enum ToolCallSlot {
    Open(OpenCall),
    Finished(ToolCall),
}

#[derive(Debug, Default)]
enum JournalState {
    #[default]
    Unstarted,
    Active {
        phase: Phase,
        reasoning: String,
        text: String,
        calls: Vec<ToolCallSlot>,
    },
}

/// Validates the semantic stream and assembles its aggregate output.
#[derive(Debug, Default)]
pub struct OutputJournal {
    state: JournalState,
}

impl OutputJournal {
    pub fn push(&mut self, event: &OutputEvent) -> Result<(), JournalError> {
        match event {
            OutputEvent::Started => match &self.state {
                JournalState::Unstarted => {
                    self.state = JournalState::Active {
                        phase: Phase::Start,
                        reasoning: String::new(),
                        text: String::new(),
                        calls: Vec::new(),
                    };
                }
                JournalState::Active { .. } => return Err(JournalError::DuplicateStart),
            },
            OutputEvent::ReasoningDelta(delta) => {
                let (reasoning, _, _) = self.advance(Phase::Reasoning)?;
                reasoning.push_str(delta);
            }
            OutputEvent::TextDelta(delta) => {
                let (_, text, _) = self.advance(Phase::Text)?;
                text.push_str(delta);
            }
            OutputEvent::ToolCallStarted { index, id, name } => {
                let (_, _, calls) = self.advance(Phase::Tools)?;
                if *index != calls.len() {
                    return Err(JournalError::UnexpectedToolIndex { index: *index });
                }
                calls.push(ToolCallSlot::Open(OpenCall {
                    id: id.clone(),
                    name: name.clone(),
                    input: String::new(),
                }));
            }
            OutputEvent::ToolInputDelta { index, fragment } => {
                let Some(ToolCallSlot::Open(call)) = self.tool_slot_mut(*index) else {
                    return Err(JournalError::ToolCallNotOpen { index: *index });
                };
                call.input.push_str(fragment);
            }
            OutputEvent::ToolCallFinished { index } => {
                let slot = self
                    .tool_slot_mut(*index)
                    .ok_or(JournalError::ToolCallNotOpen { index: *index })?;
                let ToolCallSlot::Open(call) = slot else {
                    return Err(JournalError::ToolCallNotOpen { index: *index });
                };
                let arguments = serde_json::from_str::<Map<String, Value>>(&call.input)
                    .map_err(|error| JournalError::InvalidToolInput {
                        index: *index,
                        message: error.to_string(),
                    })?;
                let id = std::mem::take(&mut call.id);
                let name = std::mem::take(&mut call.name);
                *slot = ToolCallSlot::Finished(ToolCall {
                    id,
                    name,
                    arguments,
                });
            }
        }
        Ok(())
    }

    /// Assembles the output of a stream that ended with `termination`. Output
    /// cut short by the output limit or a stop sequence may end inside a tool
    /// call; that call is incomplete and is not part of the output. Any other
    /// ending with an open call violates the stream contract.
    pub fn finish(self, termination: &Termination) -> Result<Output, JournalError> {
        let JournalState::Active {
            reasoning,
            text,
            calls,
            ..
        } = self.state
        else {
            return Err(JournalError::MissingStart);
        };
        let truncated = matches!(
            termination,
            Termination::OutputLimit | Termination::StopSequence(_)
        );
        let mut tool_calls = Vec::with_capacity(calls.len());
        for slot in calls {
            match slot {
                ToolCallSlot::Finished(call) => tool_calls.push(call),
                ToolCallSlot::Open(_) if truncated => {}
                ToolCallSlot::Open(_) => return Err(JournalError::OpenToolCall),
            }
        }
        Ok(Output {
            reasoning: (!reasoning.is_empty()).then_some(reasoning),
            text: (!text.is_empty()).then_some(text),
            tool_calls,
        })
    }

    fn advance(
        &mut self,
        next: Phase,
    ) -> Result<(&mut String, &mut String, &mut Vec<ToolCallSlot>), JournalError> {
        let JournalState::Active {
            phase,
            reasoning,
            text,
            calls,
        } = &mut self.state
        else {
            return Err(JournalError::NotStarted);
        };
        if next < *phase {
            return Err(JournalError::PhaseRegression);
        }
        *phase = next;
        Ok((reasoning, text, calls))
    }

    fn tool_slot_mut(&mut self, index: usize) -> Option<&mut ToolCallSlot> {
        match &mut self.state {
            JournalState::Active { calls, .. } => calls.get_mut(index),
            JournalState::Unstarted => None,
        }
    }
}
