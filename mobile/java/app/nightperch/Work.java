package app.nightperch;

import android.app.Notification;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.IBinder;

/** Keeps the process alive while a reply or a download is running. */
public class Work extends Service {
    private static int users;
    /** Asked to start, not yet in the foreground: stopping it now would crash the app. */
    private static boolean starting;

    static synchronized void set(Context c, boolean on) {
        users = Math.max(0, users + (on ? 1 : -1));
        try {
            if (users > 0) {
                starting = true;
                c.startForegroundService(new Intent(c, Work.class));
            } else if (!starting) {
                c.stopService(new Intent(c, Work.class));
            }
        } catch (Exception e) {
            starting = false;
            // Android does not allow it from the background; the work still runs
            android.util.Log.w("Nightperch", "foreground service: " + e);
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int id) {
        Notification n = new Notification.Builder(this, "work")
                .setSmallIcon(R.drawable.ic_stat)
                .setContentTitle("Nightperch is working")
                .build();
        if (android.os.Build.VERSION.SDK_INT >= 34) startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        else startForeground(1, n);
        synchronized (Work.class) {
            starting = false;
            // the work was over before we got here
            if (users == 0) stopSelf();
        }
        return START_NOT_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
