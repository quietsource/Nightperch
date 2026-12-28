package app.nightperch;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;

/** Wakes the app when a scheduled request is due, and after a restart. */
public class Alarms extends BroadcastReceiver {
    private static PendingResult pending;

    @Override
    public void onReceive(Context c, Intent intent) {
        synchronized (Alarms.class) {
            if (pending == null) pending = goAsync();
        }
        // at a restart there may be nothing due, and dataSync services may not start from it
        Context app = Intent.ACTION_BOOT_COMPLETED.equals(intent.getAction()) ? null : c.getApplicationContext();
        if (app != null) Work.set(app, true);
        held = app;
        Bridge.send("type", "due");
        // the receiver may not be held for long; the foreground service carries the rest
        Bridge.main.postDelayed(Alarms::release, 8000);
    }

    private static Context held;

    private static synchronized void release() {
        if (pending != null) pending.finish();
        pending = null;
    }

    static void done() {
        release();
        Context c = held;
        held = null;
        if (c != null) Work.set(c, false);
    }
}
