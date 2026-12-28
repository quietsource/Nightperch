package app.nightperch;

import android.app.Activity;
import android.content.Context;
import android.os.Handler;
import android.os.Looper;

import org.json.JSONObject;

import java.util.concurrent.CopyOnWriteArrayList;

/** The one door between Rust and Android. */
public final class Bridge {
    static Context app;
    /** The activity on screen, for things only an activity can ask. */
    static volatile Activity activity;
    static volatile boolean visible;
    static final Handler main = new Handler(Looper.getMainLooper());

    /** Whoever shows a reply outside the full app: the assistant panel and the selection dialog. */
    interface Listener {
        void onEvent(JSONObject event);
    }

    static final CopyOnWriteArrayList<Listener> listeners = new CopyOnWriteArrayList<>();

    static native void nativeInit(String filesDir, String nativeLibraryDir);

    static native void nativeEvent(String json);

    static void send(Object... pairs) {
        try {
            JSONObject o = new JSONObject();
            for (int i = 0; i + 1 < pairs.length; i += 2) o.put((String) pairs[i], pairs[i + 1]);
            nativeEvent(o.toString());
        } catch (Exception e) {
            android.util.Log.e("Nightperch", "send", e);
        }
    }

    /** Called from Rust, on any thread. */
    public static String call(String method, String json) {
        try {
            JSONObject a = new JSONObject(json);
            if (method.equals("event")) {
                main.post(() -> {
                    for (Listener l : listeners) l.onEvent(a);
                    // a question nobody can see would wait for ever
                    if ("approve".equals(a.optString("type")) && listeners.isEmpty() && !visible) {
                        Actions.notify(app, "Nightperch needs your OK", a.optString("summary"), a.optString("conv"));
                    }
                });
                return ok("");
            }
            return ok(Actions.run(app, method, a));
        } catch (SecurityException e) {
            return error("permission missing; the person can grant it under Settings in Nightperch (" + e.getMessage() + ")");
        } catch (Throwable e) {
            return error(e.getMessage() == null ? e.toString() : e.getMessage());
        }
    }

    private static String ok(String text) {
        try {
            return new JSONObject().put("ok", text).toString();
        } catch (Exception e) {
            return "{\"ok\":\"\"}";
        }
    }

    private static String error(String text) {
        try {
            return new JSONObject().put("error", text).toString();
        } catch (Exception e) {
            return "{\"error\":\"failed\"}";
        }
    }
}
