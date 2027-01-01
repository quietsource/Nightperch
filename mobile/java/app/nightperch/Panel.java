package app.nightperch;

import android.content.Context;
import android.graphics.Color;
import android.graphics.drawable.GradientDrawable;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.view.inputmethod.EditorInfo;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONObject;

/**
 * The card the assistant floats over other apps, over a soft color glow: also what the text
 * selection menu opens, and the hands-free voice conversation. Laid out after AnythingLLM's.
 */
final class Panel extends FrameLayout implements Bridge.Listener {
    interface Host {
        void close();

        void openApp(String conv);

        /** Take a photo ("camera") or choose a picture ("image") to ask about. */
        void pick(String how);

        /** Give text back to the field it was selected in; null when that is not possible. */
        Runnable replace(String text);
    }

    private static final int CARD = 0xFF1B1B1E, FILL = 0x1AFFFFFF, MUTED = 0xFF9F9FA0;

    private final Host host;
    private final LinearLayout sheet, talk, controls;
    private final View handle;
    private final TextView status, picked, seeing, attached;
    private final ScrollView scroll;
    private final EditText input;
    private final LinearLayout approve, actions, chips;
    private final TextView question;
    private final StringBuilder live = new StringBuilder(), reasoned = new StringBuilder();
    /** They have opened or closed the reasoning themselves. */
    private boolean touched;
    private final Glow glow = new Glow();
    private TextView reply, thinking, thought;
    private android.animation.ObjectAnimator beat;
    private String conv = "", waitingFor = null, screen = "", shot = "", picture = "", answer = "";
    private ImageView action;
    private boolean screenOff, replying, listening, speaking;
    private long approval;
    private boolean talking;
    boolean useScreen = true;

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private static GradientDrawable round(int color, float radius) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(color);
        d.setCornerRadius(radius);
        return d;
    }

    private TextView text(Context c, String s, float sp, int color) {
        TextView t = new TextView(c);
        t.setText(s);
        t.setTextSize(sp);
        t.setTextColor(color);
        return t;
    }

    private TextView chip(Context c, String s, Runnable on) {
        TextView t = text(c, s, 13, Color.WHITE);
        t.setBackground(round(FILL, dp(99)));
        t.setPadding(dp(12), dp(7), dp(12), dp(7));
        t.setOnClickListener(v -> on.run());
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(-2, -2);
        p.setMargins(0, dp(3), dp(8), dp(3));
        t.setLayoutParams(p);
        return t;
    }

    /** A chip that is only a picture. */
    private ImageView round(Context c, int res, String says, Runnable on) {
        ImageView v = icon(c, res, says, 0, on);
        v.setBackground(round(FILL, dp(99)));
        v.setPadding(dp(8), dp(8), dp(8), dp(8));
        v.setScaleType(ImageView.ScaleType.FIT_CENTER);
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(dp(34), dp(34));
        p.setMargins(0, 0, dp(8), 0);
        v.setLayoutParams(p);
        return v;
    }

    private LinearLayout across(Context c, LinearLayout row) {
        android.widget.HorizontalScrollView wide = new android.widget.HorizontalScrollView(c);
        wide.setHorizontalScrollBarEnabled(false);
        wide.addView(row);
        LinearLayout holder = new LinearLayout(c);
        holder.setPadding(dp(12), dp(4), dp(12), 0);
        holder.addView(wide, new LinearLayout.LayoutParams(-1, -2));
        return holder;
    }

    Panel(Context c, Host host) {
        super(c);
        this.host = host;
        setOnClickListener(v -> host.close());

        sheet = new LinearLayout(c);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackground(round(CARD, dp(28)));
        sheet.setClipToOutline(true);
        sheet.setPadding(0, 0, 0, dp(12));
        sheet.setClickable(true);

        // the pull handle, once there is a conversation to put away
        FrameLayout grip = new FrameLayout(c);
        View bar = new View(c);
        bar.setBackground(round(0xFF5A5A5E, dp(2)));
        grip.addView(bar, new FrameLayout.LayoutParams(dp(36), dp(4), Gravity.CENTER_HORIZONTAL));
        grip.setPadding(0, dp(10), 0, dp(6));
        grip.setOnTouchListener(new OnTouchListener() {
            private float from;

            @Override
            public boolean onTouch(View v, android.view.MotionEvent e) {
                float moved = Math.max(0, e.getRawY() - from);
                switch (e.getActionMasked()) {
                    case android.view.MotionEvent.ACTION_DOWN:
                        from = e.getRawY();
                        break;
                    case android.view.MotionEvent.ACTION_MOVE:
                        sheet.setTranslationY(moved);
                        break;
                    case android.view.MotionEvent.ACTION_UP:
                        if (moved > dp(90)) sheet.animate().translationY(sheet.getHeight() + dp(20)).setDuration(180).withEndAction(host::close);
                        else sheet.animate().translationY(0).setDuration(160);
                        break;
                    default:
                        sheet.animate().translationY(0).setDuration(160);
                }
                return true;
            }
        });
        handle = grip;
        sheet.addView(grip);

        // before the first question: what goes along with it
        LinearLayout row = new LinearLayout(c);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.addView(chip(c, "Open app", () -> host.openApp(conv)));
        seeing = chip(c, "Share screen", () -> {
            screenOff = !screenOff;
            showAttached();
        });
        row.addView(seeing);
        row.addView(round(c, R.drawable.ic_camera, "Ask about a photo", () -> host.pick("camera")));
        row.addView(round(c, R.drawable.ic_image, "Ask about a picture", () -> host.pick("image")));
        row.addView(round(c, R.drawable.ic_wave, "Live voice", this::live));
        controls = across(c, row);
        sheet.addView(controls);

        talk = new LinearLayout(c);
        talk.setOrientation(LinearLayout.VERTICAL);
        talk.setPadding(dp(16), 0, dp(16), dp(4));
        scroll = new ScrollView(c) {
            @Override
            protected void onMeasure(int w, int h) {
                // tall answers scroll instead of covering the whole screen
                super.onMeasure(w, MeasureSpec.makeMeasureSpec(getResources().getDisplayMetrics().heightPixels / 2, MeasureSpec.AT_MOST));
            }
        };
        scroll.setVerticalScrollBarEnabled(false);
        scroll.addView(talk);
        LinearLayout.LayoutParams fills = new LinearLayout.LayoutParams(-1, -2);
        fills.weight = 0;
        sheet.addView(scroll, fills);

        LinearLayout below = new LinearLayout(c);
        below.setOrientation(LinearLayout.VERTICAL);
        below.setPadding(dp(16), 0, dp(16), 0);
        status = text(c, "", 12, MUTED);
        status.setVisibility(GONE);
        below.addView(status);
        picked = text(c, "", 13, MUTED);
        picked.setMaxLines(3);
        picked.setVisibility(GONE);
        below.addView(picked);
        attached = chip(c, "Picture attached  ✕", () -> {
            picture = "";
            showAttached();
        });
        attached.setTextColor(Color.BLACK);
        attached.setBackground(round(Color.WHITE, dp(99)));
        below.addView(attached);

        approve = new LinearLayout(c);
        approve.setOrientation(LinearLayout.VERTICAL);
        approve.setBackground(round(FILL, dp(16)));
        approve.setPadding(dp(12), dp(10), dp(12), dp(10));
        approve.addView(text(c, "Allow this?", 12, MUTED));
        question = text(c, "", 14, Color.WHITE);
        approve.addView(question);
        LinearLayout yn = new LinearLayout(c);
        yn.addView(chip(c, "Allow", () -> decide(true)));
        yn.addView(chip(c, "Don't", () -> decide(false)));
        yn.addView(chip(c, "Stop asking", () -> {
            approve.setVisibility(GONE);
            Bridge.send("type", "approve", "id", approval, "yes", true, "always", true);
        }));
        approve.addView(yn);
        approve.setVisibility(GONE);
        below.addView(approve);
        sheet.addView(below);

        actions = new LinearLayout(c);
        actions.setVisibility(GONE);
        chips = new LinearLayout(c);
        LinearLayout offered = new LinearLayout(c);
        offered.setOrientation(LinearLayout.VERTICAL);
        offered.addView(actions);
        offered.addView(chips);
        sheet.addView(across(c, offered));

        // the prompt pill, always last
        LinearLayout pill = new LinearLayout(c);
        pill.setGravity(Gravity.BOTTOM);
        pill.setBackground(round(FILL, dp(24)));
        pill.setPadding(dp(16), 0, dp(6), 0);
        input = new EditText(c);
        input.setHint("Ask anything");
        input.setTextColor(Color.WHITE);
        input.setHintTextColor(MUTED);
        input.setTextSize(16);
        input.setBackground(null);
        input.setPadding(0, dp(12), dp(8), dp(12));
        input.setMinHeight(dp(48));
        input.setMaxHeight(dp(120));
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES | InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        input.setImeOptions(EditorInfo.IME_ACTION_SEND | EditorInfo.IME_FLAG_NO_EXTRACT_UI);
        input.setOnEditorActionListener((v, id, e) -> {
            sendTyped();
            return true;
        });
        pill.addView(input, new LinearLayout.LayoutParams(0, -2, 1));
        // one button: stop, send, or the microphone
        action = icon(c, R.drawable.ic_mic, "Speak", 0, () -> {
            if (replying || talking || listening || speaking) stop();
            else if (input.getText().toString().trim().isEmpty()) hear();
            else sendTyped();
        });
        input.addTextChangedListener(new android.text.TextWatcher() {
            public void beforeTextChanged(CharSequence s, int a, int b, int c) {
            }

            public void onTextChanged(CharSequence s, int a, int b, int c) {
                button();
            }

            public void afterTextChanged(android.text.Editable s) {
            }
        });
        pill.addView(action);
        LinearLayout.LayoutParams last = new LinearLayout.LayoutParams(-1, -2);
        last.setMargins(dp(12), dp(10), dp(12), 0);
        sheet.addView(pill, last);

        FrameLayout.LayoutParams p = new FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM);
        p.setMargins(dp(10), dp(10), dp(10), dp(10));
        addView(sheet, p);
        setOnApplyWindowInsetsListener((v, insets) -> {
            android.graphics.Insets i = insets.getInsets(android.view.WindowInsets.Type.systemBars() | android.view.WindowInsets.Type.ime());
            v.setPadding(i.left, i.top, i.right, i.bottom);
            return insets;
        });
    }

    private void button() {
        boolean stop = replying || talking || speaking;
        boolean empty = input.getText().toString().trim().isEmpty();
        // while the microphone is open the button is a white disc that swells with the voice
        action.setImageResource(listening ? R.drawable.ic_mic : stop ? R.drawable.ic_stop : empty ? R.drawable.ic_mic : R.drawable.ic_send);
        action.setContentDescription(listening ? "Listening, press to cancel" : stop ? "Stop" : empty ? "Speak" : "Send");
        action.setBackground(listening ? round(Color.WHITE, dp(99)) : null);
        action.setImageTintList(listening ? android.content.res.ColorStateList.valueOf(Color.BLACK) : null);
        if (!listening) {
            action.setScaleX(1f);
            action.setScaleY(1f);
        }
        input.setHint(listening ? "Listening…" : "Ask anything");
        status.setTextSize(listening ? 15 : 12);
        status.setTextColor(listening ? Color.WHITE : MUTED);
        glow.state(listening ? Glow.LISTENING : speaking ? Glow.SPEAKING : replying ? Glow.THINKING : Glow.IDLE);
    }

    private void note(String s) {
        status.setText(s);
        status.setVisibility(s.isEmpty() ? GONE : VISIBLE);
    }

    private void stop() {
        if (replying && !conv.isEmpty()) Bridge.send("type", "stop", "conv", conv);
        replying = listening = talking = speaking = false;
        thoughtDone();
        Voice.stopListening();
        Voice.hush();
        note("");
        button();
    }

    private ImageView icon(Context c, int res, String says, int back, Runnable on) {
        ImageView v = new ImageView(c);
        v.setImageResource(res);
        v.setContentDescription(says);
        v.setScaleType(ImageView.ScaleType.CENTER);
        if (back != 0) v.setBackground(round(back, dp(99)));
        v.setOnClickListener(x -> on.run());
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(dp(44), dp(44));
        if (back != 0) p.setMargins(dp(6), 0, 0, 0);
        v.setLayoutParams(p);
        return v;
    }

    private void showAttached() {
        boolean can = useScreen && (!screen.isEmpty() || !shot.isEmpty()) && picture.isEmpty();
        boolean on = can && !screenOff;
        seeing.setVisibility(can ? VISIBLE : GONE);
        seeing.setText(on ? "Sharing screen" : "Share screen");
        seeing.setTextColor(on ? Color.BLACK : Color.WHITE);
        seeing.setBackground(round(on ? Color.WHITE : FILL, dp(99)));
        attached.setVisibility(picture.isEmpty() ? GONE : VISIBLE);
    }

    /** A photo or picture to ask about. */
    void attach(String path) {
        picture = path;
        showAttached();
        chips.removeAllViews();
        chip("What is this?");
        chip("Look it up", "Work out what is in this picture, then search the web for it and tell me what you find.");
        chip("Read the text", "Write out the text in this picture.");
        chip("Translate", "Translate the text in this picture into my language.");
    }

    private void chip(String label) {
        chip(label, label);
    }

    private void chip(String label, String ask) {
        chips.addView(chip(getContext(), label, () -> ask(ask, !screenOff)));
    }

    /** Start listening at once, when the person has asked for that. */
    void listenNow() {
        if (getContext().checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) == android.content.pm.PackageManager.PERMISSION_GRANTED) hear();
    }

    /**
     * A phone gets the whole width. An unfolded foldable or a tablet gets a narrower sheet by the
     * right hand, clear of the hinge. Measured every time, so folding and unfolding follow at once.
     */
    @Override
    protected void onMeasure(int w, int h) {
        int width = MeasureSpec.getSize(w) - getPaddingLeft() - getPaddingRight();
        LayoutParams p = (LayoutParams) sheet.getLayoutParams();
        boolean wide = width >= dp(600);
        p.width = wide ? Math.min(dp(440), width / 2 - dp(20)) : LayoutParams.MATCH_PARENT;
        if (wide && p.width < dp(320)) p.width = dp(320);
        p.gravity = Gravity.BOTTOM | (wide ? Gravity.END : Gravity.CENTER_HORIZONTAL);
        super.onMeasure(w, h);
    }

    @Override
    protected void onAttachedToWindow() {
        super.onAttachedToWindow();
        Bridge.listeners.add(this);
    }

    @Override
    protected void onDetachedFromWindow() {
        Bridge.listeners.remove(this);
        talking = false;
        Voice.stopListening();
        Voice.hush();
        super.onDetachedFromWindow();
    }

    @Override
    protected void dispatchDraw(android.graphics.Canvas canvas) {
        // over the whole window, under the card
        glow.draw(canvas, getWidth(), getHeight());
        super.dispatchDraw(canvas);
        postInvalidateDelayed(33);
    }

    /** Start over for a new call. */
    void reset() {
        glow.restart();
        conv = "";
        screen = "";
        shot = "";
        answer = "";
        picture = "";
        screenOff = false;
        replying = listening = talking = speaking = false;
        // have the model loading while the question is still being asked
        Bridge.send("type", "warm");
        live.setLength(0);
        thoughtDone();
        talk.removeAllViews();
        reply = null;
        input.setText("");
        note("");
        picked.setVisibility(GONE);
        approve.setVisibility(GONE);
        actions.setVisibility(GONE);
        chips.removeAllViews();
        chips.setOrientation(LinearLayout.HORIZONTAL);
        handle.setVisibility(INVISIBLE);
        controls.setVisibility(VISIBLE);
        sheet.setTranslationY(0);
        showAttached();
        button();
    }

    void screenText(String text) {
        screen = text;
        showAttached();
    }

    void screenShot(String path) {
        shot = path;
        showAttached();
    }

    /** Offer things to do with a piece of text the person selected. */
    void selection(String text) {
        chips.removeAllViews();
        controls.setVisibility(GONE);
        picked.setText(text);
        picked.setVisibility(VISIBLE);
        String[][] all = {
                {"Fix grammar", "Fix the spelling and grammar"}, {"Polish", "Improve the writing"},
                {"Shorten", "Make this shorter"}, {"Formal", "Rewrite this in a formal tone"},
                {"Summarize", "Summarize this"}, {"Key points", "List the key points of this"},
                {"Explain", "Explain this"}, {"Research", "Research this on the web and report what you find"}};
        LinearLayout row = null;
        chips.setOrientation(LinearLayout.VERTICAL);
        for (int i = 0; i < all.length; i++) {
            if (i % 3 == 0) {
                row = new LinearLayout(getContext());
                chips.addView(row);
            }
            String what = all[i][1];
            row.addView(chip(getContext(), all[i][0], () -> ask(what + ". Reply with only the result.\n\n\"\"\"\n" + text + "\n\"\"\"", false)));
        }
    }

    void live() {
        talking = true;
        hear();
    }

    private void hear() {
        listening = true;
        speaking = false;
        note("Starting the microphone…");
        button();
        Voice.listen(getContext(), new Voice.Heard() {
            @Override
            public void ready() {
                if (!listening) return;
                note("Listening, speak now");
                performHapticFeedback(android.view.HapticFeedbackConstants.CONFIRM);
            }

            @Override
            public void level(float loud) {
                if (!listening) return;
                glow.level(loud);
                action.setScaleX(1f + .18f * loud);
                action.setScaleY(1f + .18f * loud);
            }

            @Override
            public void ended() {
                if (listening) note("Got it…");
            }

            public void words(String text, boolean last) {
                input.setText(text);
                if (last) {
                    listening = false;
                    note("");
                    button();
                    if (!text.isEmpty()) sendTyped();
                }
            }

            public void failed(String why) {
                note(why);
                listening = talking = false;
                button();
            }
        });
    }

    private void sendTyped() {
        String s = input.getText().toString().trim();
        if (listening) {
            listening = false;
            Voice.stopListening();
            note("");
        }
        if (!s.isEmpty() && !replying) ask(s, useScreen && !screenOff);
    }

    private void ask(String words, boolean withScreen) {
        if (replying) return;
        input.setText("");
        live.setLength(0);
        actions.setVisibility(GONE);
        chips.removeAllViews();
        picked.setVisibility(GONE);
        controls.setVisibility(GONE);
        handle.setVisibility(VISIBLE);
        // the question as a bubble on the right, the reply plain underneath
        TextView said = text(getContext(), words.length() > 300 ? words.substring(0, 300) + "…" : words, 15, Color.WHITE);
        said.setBackground(round(FILL, dp(18)));
        said.setPadding(dp(14), dp(9), dp(14), dp(9));
        LinearLayout.LayoutParams right = new LinearLayout.LayoutParams(-2, -2);
        right.gravity = Gravity.END;
        right.setMargins(dp(40), dp(10), 0, dp(10));
        talk.addView(said, right);
        thinkingRow();
        reply = text(getContext(), "", 16, Color.WHITE);
        reply.setTextIsSelectable(true);
        talk.addView(reply);
        down();
        note("");
        replying = true;
        waitingFor = "";
        boolean see = withScreen && useScreen && picture.isEmpty();
        // reading a picture is slow on a phone: the screenshot goes only when the screen has little text
        boolean look = see && screen.length() < 200;
        Bridge.send("type", "ask", "conv", conv, "text", words,
                "context", see ? screen : "", "image", !picture.isEmpty() ? picture : look ? shot : "");
        picture = "";
        screenOff = true; // the screen goes with one question, unless it is shared again
        showAttached();
        button();
    }

    /** "Thinking", folded away until pressed, with the reasoning underneath. */
    private void thinkingRow() {
        TextView head = text(getContext(), "Thinking  ▾", 13, MUTED);
        android.graphics.drawable.Drawable brain = getContext().getDrawable(R.drawable.ic_brain);
        brain.setBounds(0, 0, dp(18), dp(18));
        head.setCompoundDrawables(brain, null, null, null);
        head.setCompoundDrawablePadding(dp(8));
        head.setGravity(Gravity.CENTER_VERTICAL);
        head.setPadding(0, dp(6), 0, dp(6));
        TextView body = text(getContext(), "", 13, MUTED);
        body.setBackground(round(FILL, dp(12)));
        body.setPadding(dp(12), dp(10), dp(12), dp(10));
        body.setVisibility(GONE);
        touched = false;
        head.setOnClickListener(v -> {
            if (body.length() == 0) return;
            touched = true;
            show(body.getVisibility() != VISIBLE);
        });
        talk.addView(head);
        talk.addView(body);
        thinking = head;
        thought = body;
        reasoned.setLength(0);
        beat = android.animation.ObjectAnimator.ofInt(brain, "alpha", 255, 90);
        beat.setDuration(700);
        beat.setRepeatMode(android.animation.ValueAnimator.REVERSE);
        beat.setRepeatCount(android.animation.ValueAnimator.INFINITE);
        beat.start();
    }

    /** Open or close the reasoning, and point the arrow to match. */
    private void show(boolean open) {
        thought.setVisibility(open ? VISIBLE : GONE);
        String words = thinking.getText().toString();
        thinking.setText(open ? words.replace('▾', '▴') : words.replace('▴', '▾'));
    }

    /** The words have started: stop the brain, and drop the row if there was no reasoning. */
    private void thoughtDone() {
        if (beat == null) return;
        beat.end();
        beat = null;
        thinking.getCompoundDrawables()[0].setAlpha(255);
        if (!touched) show(false);
        thinking.setText(thought.getVisibility() == VISIBLE ? "Thought  ▴" : "Thought  ▾");
        if (thought.length() == 0) thinking.setVisibility(GONE);
    }

    private void down() {
        scroll.post(() -> scroll.fullScroll(View.FOCUS_DOWN));
    }

    private void decide(boolean yes) {
        approve.setVisibility(GONE);
        Bridge.send("type", "approve", "id", approval, "yes", yes);
    }

    @Override
    public void onEvent(JSONObject e) {
        String type = e.optString("type");
        if (type.equals("started")) {
            if (waitingFor != null) conv = e.optString("conv");
            waitingFor = null;
            return;
        }
        if (conv.isEmpty() || !conv.equals(e.optString("conv"))) return;
        if (reply == null) return;
        switch (type) {
            case "reasoning":
                if (beat == null && thought.length() == 0) thinkingRow();
                reasoned.append(e.optString("text"));
                if (!touched && beat != null && thought.getVisibility() != VISIBLE) show(true);
                thought.setText(bold(reasoned.toString()));
                break;
            case "token":
                live.append(e.optString("text"));
                String so = visible(live.toString());
                if (!so.isEmpty()) {
                    thoughtDone();
                    reply.setText(bold(so));
                }
                note("");
                down();
                break;
            case "status":
                note(e.optString("text"));
                break;
            case "saved":
                live.setLength(0);
                break;
            case "approve":
                approval = e.optLong("id");
                question.setText(e.optString("summary"));
                approve.setVisibility(VISIBLE);
                break;
            case "done":
                thoughtDone();
                replying = false;
                note("");
                button();
                answer = e.optString("text");
                reply.setText(bold(answer));
                offer();
                down();
                if (talking) readOut(() -> {
                    if (talking) hear();
                });
                break;
            case "failed":
                thoughtDone();
                replying = talking = false;
                note("");
                button();
                reply.setText(e.optString("error"));
                break;
            default:
        }
    }

    /** Read the reply aloud, with the colors moving to it. */
    private void readOut(Runnable after) {
        Voice.speak(getContext(), answer, () -> {
            speaking = false;
            button();
            if (after != null) after.run();
        }, new Voice.Speaking() {
            @Override
            public void started() {
                speaking = true;
                button();
            }

            @Override
            public void word() {
                glow.pulse();
            }
        });
    }

    /** Markdown's bold as bold, without its stars. */
    private static CharSequence bold(String s) {
        android.text.SpannableStringBuilder out = new android.text.SpannableStringBuilder();
        java.util.regex.Matcher m = java.util.regex.Pattern.compile("\\*\\*(?=\\S)(.+?)(?<=\\S)\\*\\*").matcher(s);
        int from = 0;
        while (m.find()) {
            out.append(s, from, m.start());
            int at = out.length();
            out.append(m.group(1));
            out.setSpan(new android.text.style.StyleSpan(android.graphics.Typeface.BOLD), at, out.length(), 0);
            from = m.end();
        }
        return out.append(s.substring(from));
    }

    /** Leave out thinking and tool calls while the reply is still arriving. */
    private static String visible(String s) {
        s = s.replaceAll("(?s)<think>.*?(</think>|$)", "");
        int call = s.indexOf("<tool_call>");
        return (call >= 0 ? s.substring(0, call) : s).trim();
    }

    private void offer() {
        actions.removeAllViews();
        actions.addView(chip(getContext(), "Copy", () -> {
            getContext().getSystemService(android.content.ClipboardManager.class)
                    .setPrimaryClip(android.content.ClipData.newPlainText("Nightperch", answer));
            note("Copied.");
        }));
        Runnable replace = host.replace(answer);
        if (replace != null) actions.addView(chip(getContext(), "Replace", replace));
        actions.addView(chip(getContext(), "Read aloud", () -> readOut(null)));
        actions.addView(chip(getContext(), "Open app", () -> host.openApp(conv)));
        actions.setVisibility(VISIBLE);
    }
}
