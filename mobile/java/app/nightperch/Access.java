package app.nightperch;

import android.accessibilityservice.AccessibilityService;
import android.os.Bundle;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;
import android.view.accessibility.AccessibilityWindowInfo;

import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Reads and works other apps, only when the person has switched it on. */
public class Access extends AccessibilityService {
    private static volatile Access self;
    /** The controls of the last reading, by the number they were given. */
    private static final List<AccessibilityNodeInfo> controls = new ArrayList<>();

    @Override
    protected void onServiceConnected() {
        self = this;
    }

    @Override
    public boolean onUnbind(android.content.Intent intent) {
        self = null;
        return false;
    }

    @Override
    public void onAccessibilityEvent(AccessibilityEvent event) {
    }

    @Override
    public void onInterrupt() {
    }

    private static void walk(AccessibilityNodeInfo n, StringBuilder out, int depth) {
        if (n == null || depth > 40 || out.length() > 7000 || !n.isVisibleToUser()) return;
        CharSequence text = n.getText() != null ? n.getText() : n.getContentDescription();
        boolean control = n.isClickable() || n.isEditable() || n.isCheckable();
        String words = n.isPassword() ? "(password field)" : text == null ? "" : text.toString().replace('\n', ' ');
        if (control) {
            controls.add(n);
            out.append('[').append(controls.size()).append("] ");
            out.append(n.isEditable() ? "field " : n.isCheckable() ? (n.isChecked() ? "on " : "off ") : "button ");
            out.append(words.isEmpty() ? label(n) : words).append('\n');
        } else if (!words.isEmpty()) {
            out.append(words).append('\n');
        }
        for (int i = 0; i < n.getChildCount(); i++) walk(n.getChild(i), out, depth + 1);
    }

    /** A button without words of its own takes them from what is inside it. */
    private static String label(AccessibilityNodeInfo n) {
        for (int i = 0; i < n.getChildCount(); i++) {
            AccessibilityNodeInfo k = n.getChild(i);
            if (k == null) continue;
            CharSequence t = k.getText() != null ? k.getText() : k.getContentDescription();
            if (t != null && t.length() > 0) return t.toString();
        }
        String id = n.getViewIdResourceName();
        return id == null ? "" : id.substring(id.indexOf('/') + 1);
    }

    /**
     * The app in front that is not Nightperch. The assistant's own panel lies over it, and nothing here
     * may ever press Nightperch's own buttons: that would let a model say yes to itself.
     */
    private AccessibilityNodeInfo other() {
        for (AccessibilityWindowInfo w : getWindows()) {
            if (w.getType() != AccessibilityWindowInfo.TYPE_APPLICATION) continue;
            AccessibilityNodeInfo root = w.getRoot();
            if (root != null && !getPackageName().contentEquals(String.valueOf(root.getPackageName()))) return root;
        }
        return null;
    }

    static String run(String what, JSONObject a) throws Exception {
        Access s = self;
        if (s == null) throw new Exception("screen control is off; the person turns it on in Android's accessibility settings");
        if (what.equals("press")) {
            String b = a.optString("button", "back");
            int action = b.equals("home") ? GLOBAL_ACTION_HOME : b.equals("recents") ? GLOBAL_ACTION_RECENTS
                    : b.equals("notifications") ? GLOBAL_ACTION_NOTIFICATIONS : GLOBAL_ACTION_BACK;
            s.performGlobalAction(action);
            Thread.sleep(500);
            return "Pressed " + b + ".";
        }
        AccessibilityNodeInfo root = s.other();
        if (root == null) throw new Exception("no other app is on the screen; open one first");
        synchronized (controls) {
            if (what.equals("read_screen")) {
                controls.clear();
                StringBuilder out = new StringBuilder("App: " + root.getPackageName() + "\n");
                walk(root, out, 0);
                return out.toString();
            }
            if (what.equals("tap")) {
                String target = a.getString("target").trim();
                AccessibilityNodeInfo found = null;
                if (target.matches("\\d+")) {
                    int n = Integer.parseInt(target);
                    if (n >= 1 && n <= controls.size()) found = controls.get(n - 1);
                } else {
                    List<AccessibilityNodeInfo> hits = root.findAccessibilityNodeInfosByText(target);
                    for (AccessibilityNodeInfo h : hits) {
                        AccessibilityNodeInfo p = h;
                        while (p != null && !p.isClickable()) p = p.getParent();
                        if (p != null) {
                            found = p;
                            if (String.valueOf(h.getText()).toLowerCase(Locale.ROOT).equals(target.toLowerCase(Locale.ROOT))) break;
                        }
                    }
                }
                if (found == null || !found.refresh()) throw new Exception("that control is not on the screen; read it again");
                if (!found.performAction(AccessibilityNodeInfo.ACTION_CLICK)) throw new Exception("it did not respond");
                Thread.sleep(700);
                return "Pressed.";
            }
            if (what.equals("type_text")) {
                AccessibilityNodeInfo field = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
                if (field == null || !field.isEditable()) throw new Exception("no text field has the cursor; tap one first");
                if (field.isPassword()) throw new Exception("passwords are not typed for the person");
                Bundle args = new Bundle();
                args.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, a.getString("text"));
                if (!field.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) throw new Exception("the field would not take it");
                return "Typed.";
            }
            boolean up = a.optString("direction").equals("up");
            if (!scroll(root, up ? AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD : AccessibilityNodeInfo.ACTION_SCROLL_FORWARD, 0)) {
                throw new Exception("nothing here scrolls that way");
            }
            Thread.sleep(500);
            return "Scrolled.";
        }
    }

    private static boolean scroll(AccessibilityNodeInfo n, int action, int depth) {
        if (n == null || depth > 40) return false;
        if (n.isScrollable() && n.isVisibleToUser() && n.performAction(action)) return true;
        for (int i = 0; i < n.getChildCount(); i++) if (scroll(n.getChild(i), action, depth + 1)) return true;
        return false;
    }
}
