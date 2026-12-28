package app.nightperch;

import android.content.Intent;
import android.speech.RecognitionService;
import android.speech.SpeechRecognizer;

/** Android asks an assistant for one of these. Hearing is done by the phone's own recognizer. */
public class Recognition extends RecognitionService {
    @Override
    protected void onStartListening(Intent intent, Callback callback) {
        try {
            callback.error(SpeechRecognizer.ERROR_CLIENT);
        } catch (Exception ignored) {
        }
    }

    @Override
    protected void onCancel(Callback callback) {
    }

    @Override
    protected void onStopListening(Callback callback) {
    }
}
