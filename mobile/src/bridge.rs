//! The way between Rust and Java. Rust asks Android to do things with `call`; Java hands events
//! to Rust with the `native*` methods of `app.nightperch.Bridge`.
use serde_json::{json, Value};

#[cfg(target_os = "android")]
mod imp {
    use jni::objects::{GlobalRef, JClass, JString, JValue};
    use jni::{JNIEnv, JavaVM};
    use std::sync::OnceLock;

    static VM: OnceLock<JavaVM> = OnceLock::new();
    static BRIDGE: OnceLock<GlobalRef> = OnceLock::new();

    fn text(env: &mut JNIEnv, s: &JString) -> String {
        env.get_string(s).map(Into::into).unwrap_or_default()
    }

    pub fn call(method: &str, args: &str) -> Result<String, String> {
        let (vm, class) = VM.get().zip(BRIDGE.get()).ok_or("Android is not ready yet")?;
        let mut env = vm.attach_current_thread_permanently().map_err(|e| e.to_string())?;
        let out = env.with_local_frame(16, |env| -> jni::errors::Result<String> {
            let m = env.new_string(method)?;
            let a = env.new_string(args)?;
            let class = <&JClass>::from(class.as_obj());
            let r = env.call_static_method(
                class,
                "call",
                "(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;",
                &[JValue::Object(&m), JValue::Object(&a)],
            )?;
            let s = JString::from(r.l()?);
            let out: String = env.get_string(&s)?.into();
            Ok(out)
        });
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
            return Err(format!("{method} failed on this device"));
        }
        out.map_err(|e| e.to_string())
    }

    #[no_mangle]
    pub extern "system" fn Java_app_nightperch_Bridge_nativeInit<'l>(
        mut env: JNIEnv<'l>,
        class: JClass<'l>,
        files: JString<'l>,
        libs: JString<'l>,
    ) {
        let (files, libs) = (text(&mut env, &files), text(&mut env, &libs));
        crate::data::set_dirs(&files, &libs);
        if let (Ok(vm), Ok(global)) = (env.get_java_vm(), env.new_global_ref(&class)) {
            let _ = VM.set(vm);
            let _ = BRIDGE.set(global);
        }
        crate::core::start();
    }

    #[no_mangle]
    pub extern "system" fn Java_app_nightperch_Bridge_nativeEvent<'l>(
        mut env: JNIEnv<'l>,
        _class: JClass<'l>,
        event: JString<'l>,
    ) {
        let event = text(&mut env, &event);
        crate::core::from_java(&event);
    }
}

/// Ask Java to do something. The answer is JSON: `{"ok": text}` or `{"error": text}`.
pub fn call(method: &str, args: Value) -> Result<String, String> {
    #[cfg(target_os = "android")]
    let raw = imp::call(method, &args.to_string())?;
    #[cfg(not(target_os = "android"))]
    let raw = json!({"error": format!("{method} needs Android ({args})")}).to_string();
    let v: Value = serde_json::from_str(&raw).unwrap_or_else(|_| json!({ "ok": raw }));
    match v["error"].as_str() {
        Some(e) => Err(e.to_string()),
        None => Ok(v["ok"].as_str().map(str::to_string).unwrap_or_else(|| v["ok"].to_string())),
    }
}

/// `call`, off the async threads: Android calls can take a while.
pub async fn ask(method: &'static str, args: Value) -> Result<String, String> {
    tokio::task::spawn_blocking(move || call(method, args)).await.map_err(|e| e.to_string())?
}
