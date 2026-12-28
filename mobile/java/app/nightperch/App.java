package app.nightperch;

import android.app.Application;
import android.app.NotificationChannel;
import android.app.NotificationManager;

/** Loads the Rust library in every process start, whether the screen, the assistant or an alarm woke us. */
public class App extends Application {
    @Override
    public void onCreate() {
        super.onCreate();
        NotificationManager n = getSystemService(NotificationManager.class);
        n.createNotificationChannel(new NotificationChannel("replies", "Replies and tasks", NotificationManager.IMPORTANCE_DEFAULT));
        n.createNotificationChannel(new NotificationChannel("work", "Working", NotificationManager.IMPORTANCE_LOW));
        System.loadLibrary("nightperch_mobile");
        Bridge.app = this;
        Bridge.nativeInit(getFilesDir().getAbsolutePath(), getApplicationInfo().nativeLibraryDir);
    }
}
