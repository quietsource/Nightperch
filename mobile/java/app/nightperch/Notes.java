package app.nightperch;

import android.app.Notification;
import android.service.notification.NotificationListenerService;
import android.service.notification.StatusBarNotification;

/** Reads the notifications, only when the person has given that access. */
public class Notes extends NotificationListenerService {
    private static volatile Notes self;

    @Override
    public void onListenerConnected() {
        self = this;
    }

    @Override
    public void onListenerDisconnected() {
        self = null;
    }

    static String read() throws Exception {
        Notes s = self;
        if (s == null) throw new Exception("notification access is off; the person turns it on under Settings in Nightperch");
        StringBuilder out = new StringBuilder();
        for (StatusBarNotification n : s.getActiveNotifications()) {
            if (n.getPackageName().equals(s.getPackageName()) || n.isOngoing()) continue;
            CharSequence title = n.getNotification().extras.getCharSequence(Notification.EXTRA_TITLE);
            CharSequence text = n.getNotification().extras.getCharSequence(Notification.EXTRA_TEXT);
            if (title == null && text == null) continue;
            String app;
            try {
                app = s.getPackageManager().getApplicationLabel(s.getPackageManager().getApplicationInfo(n.getPackageName(), 0)).toString();
            } catch (Exception e) {
                app = n.getPackageName();
            }
            out.append(app).append(": ").append(title == null ? "" : title).append(" — ").append(text == null ? "" : text).append('\n');
            if (out.length() > 6000) break;
        }
        return out.length() == 0 ? "No notifications." : out.toString();
    }
}
