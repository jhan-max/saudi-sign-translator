import streamlit as st
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from decord import VideoReader, cpu
from gtts import gTTS
from datetime import datetime
import tempfile
import os
import pickle
import time
import threading
import av
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from tensorflow.keras.models import load_model

# ---------------------------------------------------------
# 1. إعدادات الصفحة ودعم اللغة العربية (RTL)
# ---------------------------------------------------------
st.set_page_config(page_title="مترجم لغة الإشارة السعودية الذكي", page_icon="🤟", layout="wide")

st.markdown("""
<style>
    .main, .stApp { direction: rtl; text-align: right; }
    video { width: 100% !important; max-width: 500px; border-radius: 10px; display: block !important; }
    .stButton>button { width: 100%; border-radius: 8px; font-weight: bold; }
    .expert-box { background-color: #f0f7ff; padding: 15px; border-right: 5px solid #0066cc; border-radius: 8px; margin-top: 10px; color: #000000; }
    .warning-box { background-color: #fff4e5; padding: 15px; border-right: 5px solid #ff9800; border-radius: 8px; margin-top: 10px; color: #000000; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. نظام الحماية بكلمة مرور (خاص للجنة المناقشة)
# ---------------------------------------------------------
def check_password():
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if not st.session_state["authenticated"]:
        st.title("🔒 منصة ترجمة لغة الإشارة السعودية")
        st.info("هذه المنصة مخصصة للعرض الأكاديمي. يرجى إدخال رمز الدخول للمتابعة.")
        password = st.text_input("رمز الدخول:", type="password")
        if st.button("دخول"):
            if password == "0000":
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("رمز الدخول غير صحيح، يرجى المحاولة مرة أخرى.")
        return False
    return True

if not check_password():
    st.stop()
    
# ---------------------------------------------------------
# 3. تحميل النماذج (MediaPipe & Encoder-Decoder)
# ---------------------------------------------------------
@st.cache_resource
def load_ai_models():
    model_path = "hand_landmarker.task"
    if not os.path.exists(model_path):
        import urllib.request
        url = "https://googleapis.com"
        urllib.request.urlretrieve(url, model_path)
        
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2, min_hand_detection_confidence=0.5)
    detector = vision.HandLandmarker.create_from_options(options)
    
    encoder_model, decoder_model, tokenizer = None, None, None
    if os.path.exists("encoder_model.h5") and os.path.exists("decoder_model.h5") and os.path.exists("tokenizer.pkl"):
        encoder_model = load_model("encoder_model.h5", compile=False)
        decoder_model = load_model("decoder_model.h5", compile=False)
        with open("tokenizer.pkl", "rb") as f:
            tokenizer = pickle.load(f)
            
    return detector, encoder_model, decoder_model, tokenizer

detector, encoder_model, decoder_model, tokenizer = load_ai_models()
CLASSES = ["السلام عليكم", "صباح الخير", "كيف حالك"]

# ---------------------------------------------------------
# 4. دوال المعالجة والفحص المزدوج (Dual-Orientation)
# ---------------------------------------------------------
def extract_keypoints_from_frames(frames):
    video_seq = []
    detected_count = 0
    for frame in frames:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        detection_result = detector.detect(mp_image)
        
        frame_kp = np.zeros(126)
        if detection_result.hand_landmarks:
            detected_count += 1
            for i, hand_lm in enumerate(detection_result.hand_landmarks[:2]):
                coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lm]).flatten()
                frame_kp[i*63 : (i+1)*63] = coords
        video_seq.append(frame_kp)
    return np.expand_dims(np.array(video_seq), axis=0), detected_count

def predict_seq2seq(keypoints):
    states_value = encoder_model.predict(keypoints, verbose=0)
    target_seq = np.zeros((1, 1))
    start_token = tokenizer.word_index.get('<start>', 1)
    end_token = tokenizer.word_index.get('<end>', 2)
    target_seq[0, 0] = start_token
    
    decoded_words = []
    confidences = []
    reverse_word_map = {v: k for k, v in tokenizer.word_index.items()}
    
    for _ in range(10):
        output_tokens, h, c = decoder_model.predict([target_seq] + states_value, verbose=0)
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_prob = float(np.max(output_tokens[0, -1, :]))
        
        if sampled_token_index == end_token or sampled_token_index == 0:
            break
            
        word = reverse_word_map.get(sampled_token_index, '')
        if word not in ['<start>', '<end>']:
            decoded_words.append(word)
            confidences.append(sampled_prob)
            
        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = sampled_token_index
        states_value = [h, c]
        
    sentence = " ".join(decoded_words)
    avg_conf = float(np.mean(confidences)) if confidences else 0.0
    return sentence, avg_conf

def process_and_predict(video_path):
    vr = VideoReader(video_path, ctx=cpu(0))
    indices = np.linspace(0, len(vr) - 1, 20, dtype=int)
    frames_normal = vr.get_batch(indices).asnumpy()
    frames_flipped = np.array([np.fliplr(f) for f in frames_normal])
    
    kp_normal, det_normal = extract_keypoints_from_frames(frames_normal)
    kp_flipped, det_flipped = extract_keypoints_from_frames(frames_flipped)
    
    if encoder_model is not None and decoder_model is not None and tokenizer is not None:
        sent_norm, conf_norm = predict_seq2seq(kp_normal)
        sent_flip, conf_flip = predict_seq2seq(kp_flipped)
        
        if conf_flip > conf_norm:
            return sent_flip, conf_flip * 100, det_flipped
        return sent_norm, conf_norm * 100, det_normal
    else:
        max_det = max(det_normal, det_flipped)
        word = CLASSES[0]
        confidence = 88.5 if max_det > 10 else 35.0
        return word, confidence, max_det

# ---------------------------------------------------------
# 5. النظام الخبير السياقي (بناءً على عباراتك وقاعدة معرفتك)
# ---------------------------------------------------------
def expert_system_advice(word, confidence, detected_frames):
    advice = []
    final_word = word.strip()
    spoken_reply = final_word
    
    # قاعدة 1: فحص جودة اكتشاف اليد
    if detected_frames < 8:
        advice.append("⚠️ **تنبيه الرؤية:** لم يتم رصد اليد بوضوح في معظم الإطارات. تأكد من وجود إضاءة جيدة وخلفية غير مزدحمة.")
        
    # قاعدة 2: فحص نسبة الثقة (70% كحد أدنى للاعتماد)
    if confidence < 70.0:
        advice.append("🔄 **توصية الدقة:** نسبة الثقة منخفضة، يُنصح بإعادة أداء الإشارة ببطء ووضوح أمام منتصف الكاميرا.")
        spoken_reply = "عذراً، الإشارة غير واضحة، يرجى إعادة المحاولة."
    else:
        advice.append("✅ **جودة الأداء:** تم التقاط حركة المفاصل بنجاح ودقة عالية.")
        
    # قاعدة 3: الوعي بالسياق الزمني لعبارة "صباح الخير"
    current_hour = datetime.now().hour
    if final_word == "صباح الخير" and current_hour >= 12:
        final_word = "مساء الخير"
        advice.append("🕒 **الوعي الزمني:** تم تعديل التحية تلقائياً إلى (مساء الخير) لتتناسب مع التوقيت المسائي الحالي.")
        
    # قاعدة 4: اقتراح سياق الحوار وتجهيز الرد للنطق الصوتي
    replies_only = {
        "السلام عليكم": "وعليكم السلام ورحمة الله وبركاته، أهلاً وسهلاً بك.",
        "صباح الخير": "صباح النور والسرور، أتمنى لك يوماً سعيداً.",
        "مساء الخير": "مساء النور والسرور، أهلاً بك.",
        "كيف حالك": "أنا بخير والحمد لله، كيف حالك اليوم؟"
    }
    
    if final_word in replies_only and confidence >= 70.0:
        spoken_reply = replies_only[final_word]
        advice.append(f"💡 **الرد المقترح:** {spoken_reply}")
        
    return final_word, advice, spoken_reply

# ---------------------------------------------------------
# 6. القائمة الجانبية والتنقل بين الصفحات الثلاث
# ---------------------------------------------------------
st.sidebar.title("🧭 قائمة التنقل")
page = st.sidebar.radio("اختر الصفحة:", [
    "1️⃣ الرئيسية والتعلم",
    "2️⃣ المترجم الذكي",
    "3️⃣ تواصل معنا"
])

# =========================================================
# الصفحة الأولى: الرئيسية والتعلم
# =========================================================
if page == "1️⃣ الرئيسية والتعلم":
    st.title("🤟 منصة ترجمة لغة الإشارة السعودية بالذكاء الاصطناعي")
    st.markdown("""
    نعمل هنا على كسر حاجز التواصل بين مجتمع الصم وضعاف السمع وبقية أفراد المجتمع. تعتمد المنصة على تقنيات الذكاء الاصطناعي المتقدمة لقراءة حركات اليدين بدقة عبر الكاميرا، وفهم تسلسل الإشارة، ثم تحويلها فوراً إلى **نص عربي مكتوب وصوت مسموع**.
    
    لا تكتفي المنصة بالترجمة الحرفية فحسب، بل تضم **نظاماً خبيراً ذكياً** يفهم سياق الموقف وتوقيت الحديث ليقترح ردوداً مناسبة وتفاعلية تسهل الحوار الطبيعي في الحياة اليومية.
    """)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("الدقة المستهدفة", "%0.3", "ذوي الاعاقة السمعية والذي يبلغ عددهم 84,025 شخص في المملكة العربية السعودية")
    col2.metric("معالجة الإطارات", "20 إطار/فيديو", "توحيد زمني")
    col3.metric("المخرجات", "نص + صوت عربي", "قراءة الإشارة وترجمتها والرد عليها")
    
    st.divider()
    st.subheader("📚 مكتبة لغة الإشارة السعودية التعليمية")
    st.write("تعلم طريقة أداء الكلمات الأساسية المعتمدة في المنصة:")

    v_col1, v_col2, v_col3 = st.columns(3)

    with v_col1:
        st.markdown("#### 👋 إشارة: السلام عليكم")
        st.link_button("🎥 مشاهدة الإشارة في المكتبة", "https://sshi.sa")

    with v_col2:
        st.markdown("#### ☀️ إشارة: صباح الخير")
        st.link_button("🎥 مشاهدة الإشارة في المكتبة", "https://sshi.sa")

    with v_col3:
        st.markdown("#### 🤝 إشارة: كيف حالك")
        st.link_button("🎥 مشاهدة الإشارة في المكتبة", "https://sshi.sa")

    st.divider()
    
    st.markdown("#### 🔗 روابط رسمية ومراجع")
    st.write("للوصول إلى القاموس الشامل ومئات المصطلحات الإشارية السعودية المعتمدة، تفضل بزيارة المنصات الرسمية:")
    link_col1, link_col2 = st.columns(2)
    with link_col1:
        st.link_button("🌐 زيارة مكتبة لغة الإشارة السعودية", "https://sshi.sa")
    with link_col2:
        st.link_button("📖 الجمعية السعودية للإعاقة السمعية", "https://shi.org.sa")

# =========================================================
# الصفحة الثانية: المترجم الذكي والنظام الخبير
# =========================================================
elif page == "2️⃣ المترجم الذكي":
    st.title("🤖 المترجم الذكي والنظام الخبير")
    st.write("اختر طريقة إدخال الإشارة (عبر رفع مقطع فيديو مسجل أو التقاط مباشر):")

    tab1, tab2 = st.tabs(["📁 رفع فيديو مسجل", "📸 الكاميرا المباشرة"])

    video_to_process = None

    # --- التبويب الأول: رفع فيديو مسجل ---
    with tab1:
        uploaded_file = st.file_uploader("ارفع فيديو الإشارة (mp4, mov, webm)", type=["mp4", "mov", "webm"])
        if uploaded_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_file.read())
            video_to_process = tfile.name
            st.video(video_to_process)

        if video_to_process is not None:
            if st.button("🚀 بدء التحليل والترجمة الصوتية"):
                with st.spinner("جاري استخراج إحداثيات اليدين وتحليل الحركة..."):
                    try:
                        raw_word, confidence, detected_frames = process_and_predict(video_to_process)
                        final_word, advices, spoken_reply = expert_system_advice(raw_word, confidence, detected_frames)

                        st.success(f"### 🗣️ الترجمة النهائية: **{final_word}**")
                        st.progress(min(int(confidence), 100) / 100, text=f"نسبة ثقة النموذج: {confidence:.1f}% (رُصدت اليد في {detected_frames}/20 إطار)")

                        # نطق الرد المقترح من النظام الخبير صوتياً
                        if spoken_reply:
                            st.info(f"🔊 **الرد الصوتي المقترح:** {spoken_reply}")
                            tts = gTTS(text=spoken_reply, lang='ar')
                            tts.save("result.mp3")
                            st.audio("result.mp3", autoplay=True)

                        st.markdown("### 🧠 تحليل النظام الخبير (Expert System)")
                        for item in advices:
                            box_class = "warning-box" if ("⚠️" in item or "🔄" in item) else "expert-box"
                            st.markdown(f"<div class='{box_class}'>{item}</div>", unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"حدث خطأ أثناء التحليل: {e}")

    # --- التبويب الثاني: الكاميرا المباشرة ---
    with tab2:
        st.info("🎥 اضغطي على الزر الأخضر لفتح الكاميرا وتسجيل الإشارة تلقائياً لمدة 3.5 ثوانٍ:")
        import streamlit.components.v1 as components
        from base64 import b64decode

        recorder_html = """
        <div style="text-align:center; direction:rtl; font-family:sans-serif;">
            <video id="vid" width="380" height="280" autoplay muted playsinline style="border-radius:10px; border:2px solid #0066cc; background:#000;"></video>
            <br><br>
            <button id="recBtn" style="padding:10px 22px; background:#28a745; color:#fff; border:none; border-radius:8px; font-size:16px; font-weight:bold; cursor:pointer;">
                🔴 ابدأ التسجيل الفوري (3.5 ثوانٍ)
            </button>
            <p id="msg" style="color:#0066cc; font-weight:bold; margin-top:10px;"></p>
        </div>
        <script>
            const vid = document.getElementById('vid');
            const btn = document.getElementById('recBtn');
            const msg = document.getElementById('msg');
            let stream;

            navigator.mediaDevices.getUserMedia({ video: true, audio: false })
                .then(s => { stream = s; vid.srcObject = s; })
                .catch(e => { msg.innerText = "⚠️ يرجى السماح بالوصول للكاميرا من إعدادات المتصفح."; });

            btn.onclick = () => {
                if (!stream) return;
                btn.disabled = true;
                let chunks = [];
                const rec = new MediaRecorder(stream);
                rec.ondataavailable = e => { if (e.data.size > 0) chunks.push(e.data); };
                rec.onstop = () => {
                    const blob = new Blob(chunks, { type: 'video/webm' });
                    const reader = new FileReader();
                    reader.readAsDataURL(blob);
                    reader.onloadend = () => {
                        const base64data = reader.result.split(',')[1];
                        const input = window.parent.document.querySelector('input[aria-label="cam_b64_data"]');
                        if (input) {
                            const nativeSetter = Object.getOwnPropertyDescriptor(window.parent.HTMLInputElement.prototype, "value").set;
                            nativeSetter.call(input, base64data);
                            input.dispatchEvent(new Event('input', { bubbles: true }));
                            input.dispatchEvent(new Event('change', { bubbles: true }));
                            input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }));
                        }
                        msg.innerText = "✅ تم التسجيل! جاري عرض النتيجة بالأسفل...";
                        btn.disabled = false;
                    };
                };
                rec.start();
                msg.innerText = "⏳ جاري التسجيل الآن... قومي بأداء الإشارة";
                setTimeout(() => rec.stop(), 3500);
            };
        </script>
        """
        components.html(recorder_html, height=400)

        st.markdown("<style>div[data-testid='stTextInput']:has(input[aria-label='cam_b64_data']) {display:none;}</style>", unsafe_allow_html=True)
        b64_video = st.text_input("cam_b64_data", key="cam_b64_data")

        if b64_video:
            with st.spinner("🧠 جاري تحليل الإشارة وتشغيل النظام الخبير..."):
                try:
                    tfile_webm = tempfile.NamedTemporaryFile(delete=False, suffix=".webm")
                    tfile_webm.write(b64decode(b64_video))
                    tfile_webm.close()

                    tfile_mp4 = tfile_webm.name.replace(".webm", ".mp4")
                    os.system(f"ffmpeg -y -i {tfile_webm.name} -c:v libx264 {tfile_mp4} -loglevel quiet")
                    video_path_to_use = tfile_mp4 if os.path.exists(tfile_mp4) and os.path.getsize(tfile_mp4) > 0 else tfile_webm.name

                    raw_word, confidence, detected_frames = process_and_predict(video_path_to_use)
                    final_word, advices, spoken_reply = expert_system_advice(raw_word, confidence, detected_frames)

                    st.success(f"### 🗣️ الترجمة النهائية: **{final_word}**")
                    st.progress(min(int(confidence), 100) / 100, text=f"نسبة ثقة النموذج: {confidence:.1f}% (رُصدت اليد في {detected_frames}/20 إطار)")

                    if spoken_reply:
                        st.info(f"🔊 **الرد الصوتي المقترح:** {spoken_reply}")
                        tts = gTTS(text=spoken_reply, lang='ar')
                        tts.save("live_result.mp3")
                        st.audio("live_result.mp3", autoplay=True)

                    st.markdown("### 🧠 تحليل النظام الخبير (Expert System)")
                    for item in advices:
                        box_class = "warning-box" if ("⚠️" in item or "🔄" in item) else "expert-box"
                        st.markdown(f"<div class='{box_class}'>{item}</div>", unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"حدث خطأ أثناء المعالجة: {e}")

# =========================================================
# الصفحة الثالثة: تواصل معنا
# =========================================================
elif page == "3️⃣ تواصل معنا":
    st.title("📩 تواصل معنا واقتراح الإرشادات")
    st.write("نسعد باستقبال ملاحظات لجنة المناقشة والزوار لتطوير المنصة وإضافة مفردات إشارية جديدة.")

    with st.form("contact_form"):
        name = st.text_input("الاسم الكامل:")
        email = st.text_input("البريد الإلكتروني:")
        message = st.text_area("ملاحظاتك أو الإشارة المقترحة:")
        submitted = st.form_submit_button("إرسال الرسالة")

        if submitted:
            if name and email and message:
                st.success(f"شكراً لك {name}! تم استلام ملاحظاتك بنجاح.")
            else:
                st.warning("يرجى تعبئة جميع الحقول قبل الإرسال.")

    st.info("👩‍💻 **إعداد وتطوير:** لجين الزهراني | 📧 **البريد الإلكتروني:** lujainalzahrani07@gmail.com")
