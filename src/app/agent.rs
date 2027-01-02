//! The app's side of leading a model through coding work: the plan it waits on, and sending it back
//! when it stops before the job is done.
use super::*;
use crate::llm;
use crate::coder::{self, Plan, Why};

/// Times in a row a model is sent back without getting anything done before it is left alone.
const MAX_NUDGES: u8 = 3;
/// And in all, for one request.
const MAX_PUSHES: u8 = 30;
/// New files in one request that show a job was large after all.
const LARGE_BY_FILES: usize = 6;

impl App {
    /// The user's latest message: its id and what they typed.
    fn latest_request(&self) -> (i64, String) {
        self.messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| (m.id, crate::slash::visible(&m.content).to_string()))
            .unwrap_or_default()
    }

    fn plans_apply(&self) -> bool {
        self.settings.plan_first
            && !self.talk.on
            && !self.feat.unattended
            && self.has_folder()
            && self.perms().write
    }

    /// Whether changing anything still waits for the user to approve a plan.
    pub(super) fn plan_gate(&self) -> bool {
        if !self.plans_apply() {
            return false;
        }
        let Some(cid) = &self.cur else { return false };
        let plan = Plan::load(&self.store, cid);
        let (id, text) = self.latest_request();
        let open = !coder::open_steps(&self.todos).is_empty();
        if coder::plan_needed(plan.as_ref(), (id, &text), open) {
            return true;
        }
        self.new_files.len() >= LARGE_BY_FILES && !plan.is_some_and(|p| p.status == coder::APPROVED)
    }

    /// What is added beside a large request so the plan comes first.
    pub(super) fn plan_note(&self) -> Option<(String, &'static str)> {
        let (_, text) = self.latest_request();
        (self.plan_gate() && coder::large_job(&text)).then_some((text, coder::PLAN_NOTE))
    }

    /// A message has just been sent: if it says yes to the waiting plan, the plan is approved.
    pub(super) fn settle_plan(&mut self, text: &str) {
        let Some(cid) = self.cur.clone() else { return };
        let Some(mut plan) = Plan::load(&self.store, &cid) else { return };
        if plan.status != coder::WAITING || !(coder::approves(text) || text.starts_with("I approve the plan")) {
            return;
        }
        plan.status = coder::APPROVED.into();
        plan.approved_at = self.latest_request().0;
        plan.save(&self.store, &cid);
        self.plans.insert(plan.msg, plan.clone());
        if !plan.steps.is_empty() {
            let mut list: Vec<crate::tools::Todo> =
                plan.steps.iter().map(|s| crate::tools::Todo { task: s.clone(), status: "pending".into() }).collect();
            coder::advance(&mut list);
            self.store.kv_set(&format!("todos:{cid}"), &serde_json::to_string(&list).unwrap_or_default());
            self.todos = list;
        }
    }

    /// Keep the plan a call proposed, under the message that shows it.
    pub(super) fn keep_plan(&mut self, args: &serde_json::Value) {
        let (Some(cid), Some(msg)) = (self.cur.clone(), self.messages.last().map(|m| m.id)) else { return };
        let Ok(mut plan) = Plan::from_args(args) else { return };
        plan.msg = msg;
        plan.save(&self.store, &cid);
        self.plans.insert(msg, plan);
    }

    /// The plans and changes shown in the open chat, read once rather than every frame.
    pub(super) fn load_cards(&mut self) {
        self.diffs = self
            .messages
            .iter()
            .filter(|m| {
                m.role == "tool"
                    && (m.content.starts_with("<tool_result name=\"write_file\"")
                        || m.content.starts_with("<tool_result name=\"edit_file\""))
            })
            .filter_map(|m| self.store.kv_get(&format!("diff:{}", m.id)).map(|d| (m.id, d)))
            .collect();
        self.plans = self
            .messages
            .iter()
            .filter(|m| m.role == "tool" && m.content.starts_with("<tool_result name=\"propose_plan\" status=\"ok\""))
            .filter_map(|m| Plan::of_message(&self.store, m.id).map(|p| (m.id, p)))
            .collect();
        self.plan_view = None;
    }

    /// Only the newest plan can still be approved.
    pub(crate) fn plan_waits(&self, msg: i64) -> bool {
        self.plans.get(&msg).is_some_and(|p| p.status == coder::WAITING) && self.plans.keys().all(|k| *k <= msg)
    }

    pub(super) fn proceed_plan(&mut self, msg: i64) -> Task<Msg> {
        if self.working() || !self.plan_waits(msg) {
            return Task::none();
        }
        self.plan_view = None;
        let Some(text) = self.plans.get(&msg).map(coder::approval) else { return Task::none() };
        self.send_text(&text)
    }

    /// A new request starts the counting over.
    pub(super) fn fresh_request(&mut self) {
        self.nudges = 0;
        self.pushes = 0;
        self.cut = false;
        self.unchecked = false;
        self.untested = false;
        self.force_call = false;
        self.asked_check = false;
        self.asked_plan = false;
        self.last_reply.clear();
        self.retries = 0;
        self.last_call = Default::default();
        self.new_files.clear();
        self.unlisted = 0;
    }

    /// Models let the task list go stale while they work. After a few changes with no word on it,
    /// the result of the latest one says so.
    pub(super) fn list_reminder(&mut self, name: &str, ok: bool) -> Option<&'static str> {
        if matches!(name, "todo_write" | "todo_update") {
            self.unlisted = 0;
            return None;
        }
        if !ok || self.talk.on || !matches!(name, "write_file" | "edit_file" | "move_file" | "delete_file" | "run_command") {
            return None;
        }
        self.unlisted += 1;
        if self.unlisted < 3 || (!self.todos.is_empty() && coder::open_steps(&self.todos).is_empty()) {
            return None;
        }
        self.unlisted = 0;
        Some(if self.todos.is_empty() {
            "\n\nReminder: there is no task list for this work. Call todo_write now with its steps, then keep it current."
        } else {
            "\n\nReminder: the task list has not moved for several changes. Before anything else, call todo_update (or todo_write) so it matches what is done and what you are doing."
        })
    }

    /// Put the change a file tool just made under the message that reports it.
    pub(super) fn keep_diff(&mut self, name: &str) {
        let (Some(cid), Some(msg)) = (self.cur.clone(), self.messages.last().map(|m| m.id)) else { return };
        if !matches!(name, "write_file" | "edit_file") {
            return;
        }
        let key = format!("lastdiff:{cid}");
        if let Some(diff) = self.store.kv_get(&key).filter(|d| !d.is_empty()) {
            self.store.kv_set(&format!("diff:{msg}"), &diff);
            self.store.kv_set(&key, "");
            self.diffs.insert(msg, diff);
        }
    }

    /// A tool has finished: note what that means for the work.
    pub(super) fn track_progress(&mut self, name: &str, ok: bool, args: &serde_json::Value) {
        let path = crate::tools::arg(args, crate::tools::PATH_KEYS).and_then(|v| v.as_str()).unwrap_or("");
        match name {
            "write_file" | "edit_file" if ok => {
                let code = std::path::Path::new(path).extension().is_some_and(|x| {
                    const CODE: &[&str] = &[
                        "rs", "py", "js", "jsx", "ts", "tsx", "mjs", "cjs", "go", "java", "kt", "c", "h", "cpp", "hpp",
                        "cc", "cs", "fs", "swift", "rb", "php", "ps1", "sh", "dart", "lua", "zig", "vue", "svelte",
                    ];
                    CODE.iter().any(|c| x.eq_ignore_ascii_case(c))
                });
                self.unchecked |= code;
                self.untested |= code && path.to_lowercase().contains("test");
                if name == "write_file" {
                    self.new_files.insert(path.replace('\\', "/"));
                }
                self.nudges = 0;
            }
            // a check that ran counts, whatever it found: the model has seen the result
            "run_command" | "check_code" => {
                self.unchecked = false;
                let command = args["command"].as_str().unwrap_or("").to_lowercase();
                const RUNNERS: &[&str] = &[
                    "unittest", "pytest", "jest", "vitest", "rspec", "cargo test", "npm test", "npm run test",
                    "pnpm test", "yarn test", "go test", "dotnet test", "gradle test", "mvn test",
                ];
                if RUNNERS.iter().any(|r| command.contains(r)) {
                    self.untested = false;
                }
                if ok {
                    self.nudges = 0;
                }
            }
            "delete_file" | "move_file" | "todo_write" | "todo_update" if ok => self.nudges = 0,
            _ => {}
        }
    }

    /// In project work the model is also given the tools the way its server takes them, which even a
    /// small model gets right far more often than a format taught in the prompt.
    pub(super) fn native_tools(&mut self, engine: &llm::Engine, samp: &mut serde_json::Value) {
        let forced = std::mem::take(&mut self.force_call);
        let perms = self.perms();
        let coding = self.has_folder() && (perms.read || perms.write || perms.shell);
        let speaks = match engine {
            llm::Engine::Local(_) => true,
            llm::Engine::Remote(r) => r.ep.kind != "anthropic",
        };
        if !coding || !speaks || self.talk.on || self.no_native {
            return;
        }
        let mut defs = crate::tools::catalog(&perms, true);
        let (_, request) = self.latest_request();
        // until the plan is approved there is only looking and proposing, and it has to do one
        let planning = self.plan_gate() && coder::large_job(&request);
        if planning {
            let look = self.rounds < 4;
            defs.retain(|d| d.name == "propose_plan" || look && coder::EXPLORE_TOOLS.contains(&d.name.as_str()));
        }
        if defs.is_empty() {
            return;
        }
        samp["tools"] = crate::tools::schemas(&defs);
        // sent back to carry on: words alone will not do this time
        if planning || forced {
            samp["tool_choice"] = "required".into();
        }
    }

    /// A plan written out as the reply gets the same card as one proposed with the tool.
    pub(super) fn adopt_written_plan(&mut self, visible: &str) -> bool {
        let (_, request) = self.latest_request();
        if !self.plan_gate() || !coder::large_job(&request) {
            return false;
        }
        let Some(args) = coder::written_plan(&crate::tools::strip_calls(visible), &request) else { return false };
        if Plan::from_args(&args).is_err() {
            return false;
        }
        if let Some(m) = self.messages.iter_mut().rev().find(|m| m.role == "assistant") {
            let call = serde_json::json!({"name": "propose_plan", "arguments": &args});
            m.content = format!("<tool_call>{call}</tool_call>");
            self.store.set_message(m.id, &m.content);
            let m = m.clone();
            self.render(&m);
        }
        self.push_msg(
            "tool",
            "<tool_result name=\"propose_plan\" status=\"ok\">\nThe plan above is now shown to the user to approve. Change nothing until they do.\n</tool_result>",
        );
        self.keep_plan(&args);
        true
    }

    /// The reply called no tool. If the job is not done, say why and have the model carry on.
    pub(super) fn carry_on(&mut self, visible: &str) -> Option<Task<Msg>> {
        let cut = std::mem::take(&mut self.cut);
        if self.talk.on || self.nudges >= MAX_NUDGES || self.pushes >= MAX_PUSHES {
            return None;
        }
        let (_, request) = self.latest_request();
        let folder = self.has_folder();
        let perms = self.perms();
        let reply = crate::tools::strip_calls(visible);
        // sending a model back to say the same thing again only makes a loop
        let before = std::mem::replace(&mut self.last_reply, reply.clone());
        if self.nudges > 0 && !reply.trim().is_empty() && coder::says_the_same(&before, &reply) || coder::stuck_on_a_line(&reply) {
            self.toast("Stopped: the model was repeating itself.", true);
            return None;
        }
        let plan_needed = self.plan_gate() && coder::large_job(&request);
        let (why, mut say) = coder::push(&coder::Stop {
            reply: &reply,
            cut,
            acted: self.rounds > 0,
            can_write: folder && perms.write,
            can_shell: folder && perms.shell,
            open: coder::open_steps(&self.todos),
            plan_needed,
            request: &request,
            unchecked: (self.unchecked || self.untested) && !self.asked_check,
        })?;
        // one reminder about the plan; a second would only be ignored too
        if why == Why::NeedsPlan && std::mem::replace(&mut self.asked_plan, true) {
            return None;
        }
        if why == Why::Unchecked {
            self.asked_check = true;
            if self.untested && perms.shell {
                say = "You wrote tests and have not run them. Run them now with run_command, fix whatever fails, and only then report.".into();
            }
        }
        // the next request has to be a tool call, where words alone would only stall again
        self.force_call = !matches!(why, Why::Silent | Why::CutOff) || !coder::open_steps(&self.todos).is_empty() && why == Why::Silent;
        self.nudges += 1;
        self.pushes += 1;
        self.push_msg("tool", &format!("<tool_result name=\"continue_check\" status=\"error\">\n{say}\n</tool_result>"));
        Some(Task::batch([self.generate(), self.scroll_end()]))
    }

    /// Catches a model that is going round: the same call with the same arguments again and again.
    /// `Some` is what to tell it instead of running the call.
    pub(super) fn going_round(&mut self, call: &crate::tools::ToolCall) -> Option<String> {
        // reading what a program has printed is meant to be repeated
        if call.name == "process_output" {
            return None;
        }
        let key = format!("{} {}", call.name, call.args);
        if self.last_call.0 == key {
            self.last_call.1 += 1;
        } else {
            self.last_call = (key, 1);
        }
        (self.last_call.1 >= 3).then(|| {
            format!(
                "Not run: you have made this exact call {} times in a row and it will give the same result. Read the earlier result and do something different.",
                self.last_call.1
            )
        })
    }
}
