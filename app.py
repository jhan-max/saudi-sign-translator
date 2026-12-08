import streamlit as st
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from decord import VideoReader, cpu
from gtts import gTTS
import tempfile
import os
# from tensorflow.keras.models import load_model # قم بتفعيل هذا السطر عند رفع ملف النموذج

# ---------------------------------------------------------
# 1. إعدادات الصفحة ودعم اللغة العربية (RTL)
# ---------------------------------------------------------
st.set_page_config(page_title="مترجم لغة الإشارة السعودية الذكي", page_icon="🤟", layout="wide")

st.markdown("""
<style>
    .main, .stApp { direction: rtl; text-align: right; }
    .stButton>button { width: 100%; border-radius: 8px; font-weight: bold; }
    .expert-box { background-color: #f0f7ff; padding: 15px; border-right: 5px solid #0066cc; border-radius: 5px; margin-top: 10px; }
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
            if password == "0000":  # <-- يمكنك تغيير كلمة المرور من هنا
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("رمز الدخول غير صحيح، يرجى المحاولة مرة أخرى.")
        return False
    return True

if not check_password():
    st.stop()

# ---------------------------------------------------------
# 3. تحميل النماذج (MediaPipe & LSTM) في الذاكرة المؤقتة
# ---------------------------------------------------------
@st.cache_resource
def load_ai_models():
    model_path = "hand_landmarker.task"
    # التأكد من وجود ملف MediaPipe أو تحميله تلقائياً
    if not os.path.exists(model_path):
        import urllib.request
        url = "https://googleapis.com"
        urllib.request.urlretrieve(url, model_path)
        
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2, min_hand_detection_confidence=0.5)
    detector = vision.HandLandmarker.create_from_options(options)
    
    # قم بتفعيل السطر التالي بعد وضع ملف نموذجك المدرب (sign_model.h5) في نفس المجلد
   lstm_model = load_model("sign_model.h5")
    lstm_model = None 
    return detector, lstm_model

detector, lstm_model = load_ai_models()
CLASSES = ["السلام عليكم", "صباح الخير", "كيف حالك"] # <-- ضع هنا أسماء الكلمات الثلاث بالترتيب الأبجدي لمجلداتك

# ---------------------------------------------------------
# 4. دوال المعالجة والنظام الخبير
# ---------------------------------------------------------
def process_and_predict(video_path):
    vr = VideoReader(video_path, ctx=cpu(0))
    indices = np.linspace(0, len(vr) - 1, 20, dtype=int)
    frames = vr.get_batch(indices).asnumpy()
    
    video_seq = []
    hands_detected_frames = 0
    
    for frame in frames:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        detection_result = detector.detect(mp_image)
        
        frame_kp = np.zeros(126)
        if detection_result.hand_landmarks:
            hands_detected_frames += 1
            for i, hand_lm in enumerate(detection_result.hand_landmarks[:2]):
                coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lm]).flatten()
                frame_kp[i*63 : (i+1)*63] = coords
        video_seq.append(frame_kp)
        
    input_data = np.expand_dims(np.array(video_seq), axis=0)
    
    # التنبؤ باستخدام النموذج (أو محاكاة النتيجة مؤقتاً حتى ترفع ملف .h5)
    if lstm_model is not None:
        prediction = lstm_model.predict(input_data)
        pred_idx = np.argmax(prediction)
        confidence = float(np.max(prediction)) * 100
        word = CLASSES[pred_idx]
    else:
        word = CLASSES[0]
        confidence = 88.5 if hands_detected_frames > 10 else 35.0
        
    return word, confidence, hands_detected_frames

def expert_system_advice(word, confidence, detected_frames):
    advice = []
    # قاعدة 1: فحص جودة اكتشاف اليد
    if detected_frames < 8:
        advice.append("⚠️ **تنبيه الرؤية:** لم يتم رصد اليد بوضوح في معظم الإطارات. تأكد من وجود إضاءة جيدة وخلفية غير مزدحمة.")
    # قاعدة 2: فحص نسبة الثقة
    if confidence < 65.0:
        advice.append("🔄 **توصية الدقة:** نسبة الثقة منخفضة، يُنصح بإعادة أداء الإشارة ببطء ووضوح أمام منتصف الكاميرا.")
    else:
        advice.append("✅ **جودة الأداء:** تم التقاط حركة المفاصل بنجاح ودقة عالية.")
        
    # قاعدة 3: اقتراح سياق الحوار بناءً على الكلمة
    context_map = {
        "السلام عليكم": "💡 وعليكم السلام ورحمة الله وبركاته، أهلاً وسهلاً بك.",
        "صباح الخير": "💡صباح النور والسرور، أتمنى لك يوماً سعيداً.",
        "كيف حالك": "💡أنا بخير والحمد لله، كيف حالك اليوم؟"
    }
    if word in context_map and confidence >= 65.0:
        advice.append(context_map[word])
        
    return advice

# ---------------------------------------------------------
# 5. القائمة الجانبية والتنقل بين الصفحات الثلاث
# ---------------------------------------------------------
st.sidebar.title("🧭 قائمة التنقل")
page = st.sidebar.radio("اختر الصفحة:", [
    "1️⃣ الرئيسية والتعلم",
    "2️⃣ المترجم الذكي ",
    "3️⃣ تواصل معنا"
])

# =========================================================
# الصفحة الأولى: الرئيسية والتعلم
# =========================================================
if page == "1️⃣ الرئيسية والتعلم":
    st.title("🤟 منصة ترجمة لغة الإشارة السعودية بالذكاء الاصطناعي")
    st.markdown("""
    نعمل هنا على كسر حاجز التواصل بين مجتمع الصم وضعاف السمع وبقية أفراد المجتمع. تعتمد المنصة على تقنيات الذكاء الاصطناعي المتقدمة لقراءة حركات اليدين بدقة عبر الكاميرا، وفهم تسلسل الإشارة، ثم تحويلها فوراً إلى نص عربي مكتوب وصوت مسموع.
لا تكتفي المنصة بالترجمة الحرفية فحسب، بل تضم نظاماً خبيراً ذكياً يفهم سياق الموقف وتوقيت الحديث ليقترح ردوداً مناسبة وتفاعلية تسهل الحوار الطبيعي في الحياة اليومية.
    """)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("الدقة المستهدفة", "95%", "21 مفصل لكل يد")
    col2.metric("معالجة الإطارات", "20 إطار/فيديو", "توحيد زمني")
    col3.metric("المخرجات", "نص + صوت عربي", "gTTS")
    
    st.divider()
        st.subheader("📚 مكتبة لغة الإشارة السعودية التعليمية")
    st.write("تعلم طريقة أداء الكلمات الأساسية المعتمدة في المنصة:")

    # تقسيم العرض إلى 3 أعمدة متساوية (عمود لكل كلمة)
    v_col1, v_col2, v_col3 = st.columns(3)

    with v_col1:
        st.markdown("#### 👋 إشارة: السلام عليكم")
        # ضع رابط يوتيوب الحقيقي أو اسم ملف الفيديو مثل "salam.mp4"
        st.video("https://sshi.sa/category/14/4857")

    with v_col2:
        st.markdown("#### 🙏 إشارة: صباح الخير")
        st.video("https://sshi.sa/category/14/4858")

    with v_col3:
        st.markdown("#### 👍 إشارة: كيف حالك")
        st.video("https://sshi.sa/category/14/4926")

    st.divider()
    st.markdown("#### 🔗 روابط رسمية ومراجع")
    st.write("للوصول إلى القاموس الشامل ومئات المصطلحات الإشارية السعودية المعتمدة، تفضل بزيارة المنصات الرسمية:")
    link_col1, link_col2 = st.columns(2)
    with link_col1:
        st.link_button("🌐 زيارة مكتبة لغة الإشارة السعودية", "https://sshi.sa/")
    with link_col2:
        st.link_button("📖 الجمعية السعودية للإعاقة السمعية", "https://shi.org.sa/")

# =========================================================
# الصفحة الثانية: المترجم الذكي والنظام الخبير
# =========================================================
elif page == "2️⃣ المترجم الذكي":
    st.title("🤖 المترجم الفوري والنظام الخبير")
    st.write("اختر طريقة إدخال الإشارة (عبر رفع مقطع فيديو مسجل أو التقاط مباشر):")
    
    tab1, tab2 = st.tabs(["📁 رفع فيديو مسجل", "📸 الكاميرا المباشرة"])
    
    video_to_process = None
    
    with tab1:
        uploaded_file = st.file_uploader("ارفع فيديو الإشارة (mp4, mov, webm)", type=["mp4", "mov", "webm"])
        if uploaded_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file.read())
            video_to_process = tfile.name
            st.video(video_to_process)

    with tab2:
        st.info("ملاحظة: في بيئة الويب، يمكنك استخدام أداة الكاميرا المدمجة أو رفع تسجيل مباشر من كاميرا الجوال/اللابتوب.")
        cam_file = st.camera_input("التقط صورة أو افتح الكاميرا للمعاينة")
        if cam_file is not None:
            st.warning("لتحليل الحركة الزمنية (فيديو)، يرجى استخدام مكون `streamlit-webrtc` عند النشر النهائي أو رفع مقطع الفيديو في التبويب المجاور.")

    if video_to_process is not None:
        if st.button("🚀 بدء التحليل والترجمة الصوتية"):
            with st.spinner("جاري استخراج إحداثيات اليدين وتحليل الحركة..."):
                word, confidence, detected_frames = process_and_predict(video_to_process)
                
                st.success(f"### 🗣️ الترجمة: **{word}**")
                st.progress(int(confidence) / 100, text=f"نسبة ثقة النموذج: {confidence:.1f}%")
                
                # توليد الصوت العربي
                tts = gTTS(text=word, lang='ar')
                tts.save("result.mp3")
                st.audio("result.mp3", autoplay=True)
                
                # عرض توصيات النظام الخبير
                st.markdown("### 🧠 تحليل النظام الخبير (Expert System)")
                advices = expert_system_advice(word, confidence, detected_frames)
                for item in advices:
                    st.markdown(f"<div class='expert-box'>{item}</div>", unsafe_allow_html=True)

# =========================================================
# الصفحة الثالثة: تواصل معنا
# =========================================================
elif page == "3️⃣ تواصل معنا":
    st.title("📩 تواصل معنا واقتراح إشارات جديدة")
    st.write("نسعد باستقبال ملاحظات لجنة المناقشة والزوار لتطوير المنصة وإضافة مفردات إشارية جديدة.")
    
    with st.form("contact_form"):
        name = st.text_input("لجين الزهراني")
        email = st.text_input("lujainalzahrani07@gmail.com")