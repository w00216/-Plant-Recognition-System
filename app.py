# -*- coding: utf-8 -*-
import os
import json
import hashlib
import datetime
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import random
from PIL import Image, ExifTags
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from supabase import create_client, Client

# ================= 1. 页面基本配置 =================
st.set_page_config(
    page_title="云南珍稀保护植物智能识别系统",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ADMIN_USER = "云晓植"
ADMIN_PASS = "Wxq@0216"
EXPERT_CODE = "EXPERT2024"

# ================= 2. 数据库连接 =================
@st.cache_resource
def init_supabase() -> Client:
    try:
        url = st.secrets["connections"]["supabase"]["SUPABASE_URL"]
        key = st.secrets["connections"]["supabase"]["SUPABASE_KEY"]
        return create_client(url, key)
    except Exception as e:
        st.error(f"❌ 数据库连接失败，请检查 Secrets 配置：{e}")
        st.stop()

supabase = init_supabase()

# ================= 3. 相似植物数据库 =================
SIMILAR_PLANTS = {
    "云南蓝果树": [{"name": "华南蓝果树", "diff": "本种比较纤细，叶片薄纸质且较小，近椭圆形，叶柄短而纤细；果实近卵圆形或倒卵圆形。"}],
    "五针白皮松": [{"name": "白皮松", "diff": "白皮松针叶为3针一束，老干树皮呈不规则鳞状块片脱落；五针白皮松为5针一束。"}],
    "华盖木": [{"name": "木莲", "diff": "华盖木属与木莲属等特征相似，但华盖木为单种属，可通过花被片9片、外轮最大及聚合果形态区分。"}],
    "希陶木": [{"name": "白大凤属", "diff": "希陶木属为雌雄异株，雌雄花着生于退化的短枝上，雌花存在花盘，与近缘属有显著区别。"}],
    "景东翅子树": [{"name": "截裂翅子树", "diff": "景东翅子树叶顶端不裂，而截裂翅子树叶顶端有浅裂；本种花瓣倒卵形，宽约2.8厘米。"}],
    "朱红大杜鹃": [{"name": "两色杜鹃", "diff": "花冠为漏斗状钟形，深蔷薇色至深红色，管状部外面密生绒毛；叶下面密被白色或黄褐色绒毛。"}],
    "滇重楼": [{"name": "七叶一枝花", "diff": "七叶一枝花的花瓣较短，长度通常只有萼片的1/2至1/3，且常反折向下；滇重楼花瓣与萼片近等长或更长。"}],
    "漾濞槭": [{"name": "贡山槭", "diff": "漾濞槭叶片为掌状5裂，下表面有浓密白色绒毛；贡山槭通常为3裂。"}],
    "绿春苏铁": [{"name": "宽叶苏铁", "diff": "绿春苏铁的大孢子叶顶片近圆形，顶裂片不明显，胚珠仅2枚，种子较大（注：单羽苏铁现已并入宽叶苏铁）。"}],
    "红河橙、宜昌橙": [{"name": "箭叶橙", "diff": "红河橙的叶柄翅窄长圆形，总状花序具5-9朵花；宜昌橙翼叶与身叶近等大，多为单花（注：马蜂柑正名为箭叶橙）。"}]
}

# ================= 4. 数据库工具函数 =================
def hash_password(password): return hashlib.sha256(password.encode()).hexdigest()

def load_users():
    try:
        response = supabase.table('users').select('*').execute()
        users_dict = {}
        for row in response.data:
            users_dict[row['username']] = {
                "password": row['password'],
                "role": row['role'],
                "read_messages": row.get('read_messages', [])
            }
        return users_dict
    except Exception:
        return {}

def save_user(username, password, role):
    try:
        supabase.table('users').insert({
            "username": username,
            "password": hash_password(password),
            "role": role,
            "read_messages": []
        }).execute()
        return True
    except Exception:
        return False

def update_user_read_msg(username, msg_time):
    try:
        res = supabase.table('users').select('read_messages').eq('username', username).execute()
        if res.data:
            old_msgs = res.data[0].get('read_messages', [])
            if msg_time not in old_msgs:
                old_msgs.append(msg_time)
                supabase.table('users').update({'read_messages': old_msgs}).eq('username', username).execute()
    except Exception:
        pass

def load_messages():
    try:
        response = supabase.table('messages').select('*').order('time', desc=True).execute()
        return response.data
    except Exception:
        return []

def save_message(msg):
    try:
        supabase.table('messages').insert({"content": msg}).execute()
        return True
    except Exception:
        return False

def upload_image_to_storage(image_file, filename):
    """上传图片到 Supabase Storage 并返回公网 URL"""
    try:
        image_file.seek(0)
        file_bytes = image_file.read()
        supabase.storage.from_("plant-images").upload(
            path=filename,
            file=file_bytes,
            file_options={"content-type": "image/jpeg", "upsert": "true"}
        )
        public_url = supabase.storage.from_("plant-images").get_public_url(filename)
        return public_url
    except Exception as e:
        print("上传 Storage 失败:", e)
        return None

def log_history(username, predicted_class, confidence, image_path, location):
    try:
        supabase.table('history').insert({
            "username": username,
            "predicted_class": predicted_class,
            "confidence": float(confidence),
            "image_path": image_path,
            "location": location
        }).execute()
    except Exception:
        pass

def save_feedback(image_name, predicted, corrected, note):
    try:
        supabase.table('feedback').insert({
            "username": st.session_state['username'],
            "image_name": image_name,
            "predicted": predicted,
            "corrected": corrected,
            "note": note
        }).execute()
    except Exception:
        pass

def load_feedback():
    try:
        response = supabase.table('feedback').select('*').order('time', desc=True).execute()
        return response.data
    except Exception:
        return []

def extract_gps(image_file):
    try:
        image_file.seek(0)
        img = Image.open(image_file)
        exif = img.getexif()
        if exif:
            gps_info = exif.get(34853)
            if gps_info:
                def _to_deg(value):
                    d, m, s = [float(v) for v in value]
                    return d + (m / 60.0) + (s / 3600.0)
                lat = _to_deg(gps_info[2])
                lon = _to_deg(gps_info[4])
                if gps_info[1] == 'S': lat = -lat
                if gps_info[3] == 'W': lon = -lon
                return f"{lat:.6f}, {lon:.6f}"
    except Exception:
        pass
    return "无GPS信息"

# ================= 5. 登录与注册 =================
if 'logged_in' not in st.session_state:
    st.session_state.update({'logged_in': False, 'username': "", 'role': "", 'admin_view': 'recognize'})

if not st.session_state['logged_in']:
    st.markdown("<h1 style='text-align: center; color: #2D6A4F; margin-top: 50px;'>🌿 云南珍稀保护植物智能识别系统</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #64748b;'>请登录或注册以使用系统</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        auth_tab1, auth_tab2 = st.tabs(["🔑 登录", "📝 注册"])
        with auth_tab1:
            login_user = st.text_input("账号", key="login_user").strip()
            login_pass = st.text_input("密码", type="password", key="login_pass").strip()
            
            if st.button("登录", use_container_width=True):
                # 1. 最高优先级硬编码管理员/内置测试账号
                if login_user == ADMIN_USER and login_pass == ADMIN_PASS:
                    st.session_state.update({'logged_in': True, 'username': login_user, 'role': 'admin', 'admin_view': 'recognize'})
                    st.rerun()
                elif login_user == "expert1" and login_pass == "123456":
                    st.session_state.update({'logged_in': True, 'username': login_user, 'role': 'expert', 'admin_view': 'recognize'})
                    st.rerun()
                elif login_user == "user1" and login_pass == "123456":
                    st.session_state.update({'logged_in': True, 'username': login_user, 'role': 'user', 'admin_view': 'recognize'})
                    st.rerun()
                else:
                    # 2. 数据库账号验证（兼容哈希与明文旧账号）
                    users = load_users()
                    if login_user in users:
                        stored_pw = users[login_user]["password"]
                        if stored_pw == hash_password(login_pass) or stored_pw == login_pass:
                            if stored_pw == login_pass:
                                try:
                                    supabase.table('users').update({"password": hash_password(login_pass)}).eq('username', login_user).execute()
                                except Exception:
                                    pass
                            st.session_state.update({'logged_in': True, 'username': login_user, 'role': users[login_user]["role"], 'admin_view': 'recognize'})
                            
                            msgs = load_messages()
                            if msgs:
                                latest_msg = msgs[0]
                                read_msgs = users[login_user].get("read_messages", [])
                                if latest_msg['time'] not in read_msgs:
                                    st.session_state['new_notice'] = latest_msg['content']
                                    update_user_read_msg(login_user, latest_msg['time'])
                            st.rerun()
                        else:
                            st.error("账号或密码错误！请检查密码或重新注册。")
                    else:
                        st.error("账号或密码错误！请检查密码或重新注册。")

        with auth_tab2:
            reg_user = st.text_input("设置账号", key="reg_user").strip()
            reg_pass = st.text_input("设置密码", type="password", key="reg_pass")
            reg_role = st.selectbox("选择身份", ["普通用户", "专家"])
            
            expert_code_input = ""
            email_code_input = ""
            
            if reg_role == "专家":
                st.info("💡 专家注册需进行邮箱验证")
                reg_email = st.text_input("请输入邮箱", key="reg_email").strip()
                
                col_code1, col_code2 = st.columns([1, 1])
                with col_code1:
                    email_code_input = st.text_input("请输入验证码", type="password", key="email_code_input")
                with col_code2:
                    if st.button("获取验证码", key="btn_send_code", use_container_width=True):
                        if reg_email and "@" in reg_email:
                            code = str(random.randint(100000, 999999))
                            st.session_state['sys_email_code'] = code
                            st.session_state['sys_email_target'] = reg_email
                            st.success(f"模拟邮件已发送至 {reg_email}，验证码：{code}")
                        else:
                            st.error("请输入格式正确的邮箱")
                            
                expert_code_input = st.text_input("专家邀请码（测试码：EXPERT2024）", type="password")
            
            if st.button("注册", use_container_width=True):
                users = load_users()
                if reg_user in users or reg_user in ["user1", "expert1", ADMIN_USER]: 
                    st.error("该账号已存在或不可用！")
                elif not reg_user or not reg_pass: 
                    st.error("账号和密码不能为空！")
                elif reg_role == "专家":
                    if expert_code_input != EXPERT_CODE:
                        st.error("专家邀请码错误！")
                    elif email_code_input != st.session_state.get('sys_email_code') or reg_email != st.session_state.get('sys_email_target'):
                        st.error("邮箱验证码错误或未获取！")
                    else:
                        if save_user(reg_user, reg_pass, "expert"):
                            st.success("专家账号已写入云端数据库，请登录！")
                        else:
                            st.error("注册失败，请检查网络或数据库配置。")
                else:
                    if save_user(reg_user, reg_pass, "user"):
                        st.success("普通用户已写入云端数据库，请登录！")
                    else:
                        st.error("注册失败，请检查网络或数据库配置。")
    st.stop()

# ================= 6. 算法与配置 =================
def make_gradcam_heatmap(img_array, model, pred_index=None):
    base_model = model.layers[0]
    last_conv_layer_name = 'top_activation' 
    try:
        grad_model = Model([base_model.inputs], [base_model.get_layer(last_conv_layer_name).output, model.output])
    except:
        for layer in reversed(base_model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break
        grad_model = Model([base_model.inputs], [base_model.get_layer(last_conv_layer_name).output, model.output])
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None: pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()

def display_gradcam(img_path, heatmap, alpha=0.4):
    img = tf.keras.preprocessing.image.load_img(img_path)
    img = tf.keras.preprocessing.image.img_to_array(img)
    heatmap = np.uint8(255 * heatmap)
    jet = cm.get_cmap("jet")
    jet_heatmap = jet(np.arange(256))[:, :3][heatmap]
    jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = tf.keras.preprocessing.image.img_to_array(jet_heatmap)
    return tf.keras.preprocessing.image.array_to_img(jet_heatmap * alpha + img)

if 'dark_mode' not in st.session_state: st.session_state['dark_mode'] = False
dark_mode = st.session_state['dark_mode']

if dark_mode:
    bg_app, text_app, sidebar_bg = "#0f1712", "#e8f5e9", "#152019"
    title_color, sub_color = "#4CAF50", "#a3b8a6"
    card_bg, card_border, card_text = "#1a261f", "#2a3d31", "#e8f5e9"
    warn_bg, warn_border, warn_text = "#2a1f1f", "#ef5350", "#ffcdd2"
    btn_bg = "#4CAF50"
else:
    bg_app, text_app, sidebar_bg = "#F4F7F4", "#1B4332", "#FFFFFF"
    title_color, sub_color = "#2D6A4F", "#64748b"
    card_bg, card_border, card_text = "#FFFFFF", "#E2E8F0", "#1B4332"
    warn_bg, warn_border, warn_text = "#FFF3E0", "#F57C00", "#E65100"
    btn_bg = "#2D6A4F"

theme_css = f"""
<style>
    header[data-testid="stHeader"] {{ background: transparent !important; }}
    #MainMenu {{ visibility: hidden; }}
    .block-container {{ padding-top: 2rem; }}
    .stApp {{ background-color: {bg_app} !important; color: {text_app} !important; }}
    [data-testid="stSidebar"] {{ background-color: {sidebar_bg} !important; border-right: 1px solid {card_border} !important; }}
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] span {{ color: {text_app} !important; }}
    .hero-title {{ color: {title_color} !important; font-size: 2.8rem; font-weight: 800; margin-bottom: 0px; }}
    .hero-subtitle {{ color: {sub_color} !important; font-size: 1.1rem; margin-bottom: 2rem; }}
    .custom-card {{ background-color: {card_bg} !important; border: 1px solid {card_border} !important; border-left: 5px solid {title_color} !important; padding: 24px; border-radius: 12px; color: {card_text} !important; margin-bottom: 15px; }}
    .upload-info {{ background-color: {sidebar_bg} !important; border: 1px dashed {title_color} !important; color: {text_app} !important; padding: 20px; border-radius: 12px; text-align: center; }}
    .similar-warn {{ background-color: {warn_bg} !important; border-left: 5px solid {warn_border} !important; padding: 16px 20px !important; border-radius: 8px !important; margin-top: 15px; }}
    .similar-title {{ color: {warn_text} !important; font-weight: bold; font-size: 1.1rem; }}
    .similar-text {{ color: {warn_text} !important; font-size: 0.95rem; line-height: 1.5; }}
    .stButton>button {{ background-color: {btn_bg} !important; color: white !important; border-radius: 8px !important; }}
    .stButton>button:hover {{ transform: translateY(-2px); box-shadow: 0 4px 10px rgba(0,0,0,0.15) !important; }}
</style>
"""
st.markdown(theme_css, unsafe_allow_html=True)

if 'new_notice' in st.session_state:
    st.toast(f"📢 系统最新公告: {st.session_state['new_notice']}", icon="📢")
    del st.session_state['new_notice']

# ================= 7. 侧边栏 =================
with st.sidebar:
    st.markdown("### ⚙️ 界面控制")
    role_name = "👑 管理员" if st.session_state['role']=='admin' else "🔬 专家" if st.session_state['role']=='expert' else "🌱 普通用户"
    st.info(f"👤 欢迎，**{st.session_state['username']}**\n\n当前身份：{role_name}")
    
    if st.button("🚪 退出登录", use_container_width=True):
        st.session_state.update({'logged_in': False, 'username': "", 'role': ""})
        st.rerun()
    
    if st.session_state['role'] == "admin":
        st.write("---")
        st.markdown("### 🛠️ 管理员导航")
        admin_view = st.radio("选择后台功能", ["🌿 基础识别系统", "📊 全平台数据", "👥 用户管理", "📢 发布公告", "💡 纠错反馈"])
        if admin_view == "🌿 基础识别系统": st.session_state['admin_view'] = 'recognize'
        elif admin_view == "📊 全平台数据": st.session_state['admin_view'] = 'data'
        elif admin_view == "👥 用户管理": st.session_state['admin_view'] = 'users'
        elif admin_view == "📢 发布公告": st.session_state['admin_view'] = 'notice'
        elif admin_view == "💡 纠错反馈": st.session_state['admin_view'] = 'feedback'

    st.write("---")
    if st.toggle("🌙 开启深色模式", value=dark_mode): st.session_state['dark_mode'] = True
    else: st.session_state['dark_mode'] = False
    if st.session_state['dark_mode'] != dark_mode: st.rerun()
    
    if st.session_state['role'] in ["expert", "admin"]:
        st.write("---")
        st.markdown("### 🔬 专家分析工具")
        show_gradcam = st.toggle("🔥 开启 Grad-CAM 热力图", value=False)
        st.caption("提示：热力图能解释 AI 关注的图像区域。")

    st.write("---")
    st.markdown("### 🌿 云南保护植物名录")
    st.caption("系统当前支持鉴定以下 10 种珍稀植物：")
    
    local_plant_levels = {
        "云南蓝果树": "一级", "五针白皮松": "一级", "华盖木": "一级", "绿春苏铁": "一级",
        "景东翅子树": "二级", "朱红大杜鹃": "二级", "漾濞槭": "二级", "红河橙、宜昌橙": "二级",
        "希陶木": "省级", "滇重楼": "省级"
    }
    
    for p_name, p_level in local_plant_levels.items():
        st.markdown(
            f"""
            <div style="display: flex; justify-content: space-between; align-items: center; padding: 8px 0; border-bottom: 1px dashed rgba(150, 150, 150, 0.3);">
                <span style="font-size: 15px;">🌱 {p_name}</span>
                <span style="font-size: 14px; font-weight: bold;">{p_level}</span>
            </div>
            """, 
            unsafe_allow_html=True
        )

# ================= 8. 加载模型 =================
MODEL_PATH = os.path.join(BASE_DIR, "plant_model.h5")
IMG_SIZE = (224, 224)
IPLANT_NAME_MAPPING = {"红河橙、宜昌橙": "宜昌橙"}
@st.cache_resource
def load_plant_model(): return load_model(MODEL_PATH)
try: model = load_plant_model(); model_loaded = True
except Exception as e: model_loaded = False; st.error(f"❌ 模型加载失败: {e}")

CLASS_JSON_PATH = os.path.join(BASE_DIR, "class_indices.json")
with open(CLASS_JSON_PATH, 'r', encoding='utf-8') as f: class_indices = json.load(f)
idx_to_class = {v: k for k, v in class_indices.items()}
plant_levels = {"云南蓝果树": "一级", "五针白皮松": "一级", "华盖木": "一级", "绿春苏铁": "一级", "景东翅子树": "二级", "朱红大杜鹃": "二级", "漾濞槭": "二级", "红河橙、宜昌橙": "二级", "希陶木": "省级", "滇重楼": "省级"}

# ================= 9. 核心识别 UI =================
def render_recognition_ui():
    col1, col2 = st.columns([1, 1.2], gap="large")
    
    max_files = 5 if st.session_state['role'] == "user" else 50
    
    with col1:
        st.markdown(f"#### 📸 图片采集区 (最多 {max_files} 张)")
        uploaded_files = st.file_uploader("点击或拖拽上传植物照片", type=["jpg", "jpeg", "png"], accept_multiple_files=True, label_visibility="collapsed")
        
        if uploaded_files:
            if len(uploaded_files) > max_files:
                st.warning(f"当前身份最多只能上传 {max_files} 张图片，已自动截取前 {max_files} 张。")
                uploaded_files = uploaded_files[:max_files]
                
            for i, uf in enumerate(uploaded_files):
                st.image(uf, caption=f"待识别图像 {i+1}", use_column_width=True)
            btn_predict = st.button("开始识别", use_container_width=True)
        else:
            st.markdown('<div class="upload-info">👆 请上传一张或多张清晰的植物照片</div>', unsafe_allow_html=True)
            btn_predict = False

    with col2:
        st.markdown("#### 📊 物种鉴定结果")
        if uploaded_files and btn_predict and model_loaded:
            for i, uf in enumerate(uploaded_files):
                st.markdown(f"--- \n#### 图 {i+1}: {uf.name}")
                with st.spinner(f"AI 正在分析图 {i+1}..."):
                    location_str = extract_gps(uf)
                    
                    uf.seek(0)
                    image = Image.open(uf)
                    img = image.convert('RGB').resize(IMG_SIZE)
                    img_array = preprocess_input(np.expand_dims(img_to_array(img), axis=0)).astype('float32')
                    predictions = model.predict(img_array, verbose=0)
                    
                    probs = predictions[0]
                    top5_indices = np.argsort(probs)[::-1][:5]
                    top5_results = [(idx_to_class.get(idx, "未知"), probs[idx] * 100) for idx in top5_indices]
                    predicted_class, confidence = top5_results[0]
                    
                    if confidence < 80.0:
                        st.error(f"❌ 图 {i+1} 拒绝识别：可能不是植物或不在系统支持范围内。")
                    else:
                        now_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
                        safe_filename = f"{now_str}_{i}_{uf.name}"
                        saved_img_path = os.path.join(UPLOAD_DIR, safe_filename)
                        image.convert('RGB').save(saved_img_path)
                        # ⭐ 上传到 Supabase Storage，获取公网 URL
                        public_url = upload_image_to_storage(uf, safe_filename)
                        history_img_path = public_url if public_url else saved_img_path
                        log_history(st.session_state['username'], predicted_class, confidence, history_img_path, location_str)

                        level = plant_levels.get(predicted_class, "保护物种")
                        
                        st.markdown(f"""
                            <div class="custom-card">
                                <h2 style="margin-top:0; color: {title_color}; font-size: 2rem;">🌱 {predicted_class}</h2>
                                <div style="margin-top: 15px; display: flex; flex-wrap: wrap; gap: 20px; align-items: center;">
                                    <div>
                                        <span style="font-size: 1.1rem; color: {sub_color};">保护级别：</span>
                                        <span style="color: {warn_border}; font-weight: bold; font-size: 1.1rem; border: 1px solid {warn_border}; padding: 3px 10px; border-radius: 20px; margin-left: 10px;">{level}</span>
                                    </div>
                                    <div>
                                        <span style="font-size: 1.1rem; color: {sub_color};">📍 拍摄地点：</span>
                                        <span style="font-weight: bold; font-size: 1.1rem;">{location_str}</span>
                                    </div>
                                </div>
                                <p style="font-size: 1.1rem; margin-top: 15px; color: {sub_color};">
                                    模型置信度：<b style="color: {text_app};">{confidence:.2f}%</b>
                                </p>
                            </div>
                        """, unsafe_allow_html=True)
                        st.progress(int(confidence))
                        st.success(f"✅ 图 {i+1} 鉴定结果可靠。")
                        
                        query_name = IPLANT_NAME_MAPPING.get(predicted_class, predicted_class)
                        
                        if st.session_state['role'] == "user":
                            st.markdown(f"""
                                <a href="https://www.iplant.cn/info/{query_name}" target="_blank" style="text-decoration:none;">
                                    <div style="background-color: {card_bg}; color: {title_color}; padding: 14px 20px; border-radius: 8px; border: 1px solid {title_color}; font-weight: 600; text-align: center; margin-top: 20px;">
                                        🔗 查看「{predicted_class}」官方完整形态描述与标本记录 ↗
                                    </div>
                                </a>
                            """, unsafe_allow_html=True)
                        
                        else:
                            st.markdown("### 🔬 专业深度分析")
                            
                            st.markdown(f"""
                                <div style="margin-bottom: 20px;">
                                    <a href="https://www.iplant.cn/info/{query_name}" target="_blank" style="text-decoration:none;">
                                        <div style="background-color: {card_bg}; color: {title_color}; padding: 14px 20px; border-radius: 8px; border: 1px solid {title_color}; font-weight: 600; text-align: center; box-shadow: 0 2px 5px rgba(0,0,0,0.05); transition: all 0.3s;">
                                            🔗 查看当前鉴定物种「{predicted_class}」官方完整资料 ↗
                                        </div>
                                    </a>
                                </div>
                            """, unsafe_allow_html=True)
                            
                            c_top5, c_sim = st.columns([1, 1])
                            with c_top5:
                                st.markdown("##### 📈 模型内部 Top-5 分布")
                                df_top5 = pd.DataFrame(top5_results, columns=["候选物种", "预测概率"])
                                df_top5["预测概率"] = df_top5["预测概率"].apply(lambda x: f"{x:.2f}%")
                                st.dataframe(df_top5, use_container_width=True, hide_index=True)
                                
                            with c_sim:
                                st.markdown("##### ⚠️ 外部相似物种预警")
                                if predicted_class in SIMILAR_PLANTS:
                                    for sim in SIMILAR_PLANTS[predicted_class]:
                                        sim_query = sim['name'].split(' ')[0] if ' ' in sim['name'] else sim['name']
                                        sim_url = f"https://www.iplant.cn/info/{sim_query}"
                                        st.markdown(f"""
                                            <div class="similar-warn" style="margin-top:5px;">
                                                <div class="similar-title">🚨 极高风险混淆：{sim['name']}</div>
                                                <div class="similar-text" style="font-size:0.85rem; margin-top:8px;">
                                                    <b>鉴别要点：</b>{sim['diff']}<br><br>
                                                    🔗 <a href="{sim_url}" target="_blank" style="color:{warn_text}; font-weight:bold;">查阅相似物种资料</a>
                                                </div>
                                            </div>
                                        """, unsafe_allow_html=True)
                                else:
                                    st.info("该物种暂无记录在案的极高风险混淆种。")

                            if show_gradcam:
                                st.markdown("##### 🔥 AI 特征注意力热力图")
                                try:
                                    heatmap = make_gradcam_heatmap(img_array, model, pred_index=top5_indices[0])
                                    superimposed_img = display_gradcam(saved_img_path, heatmap)
                                    gc1, gc2 = st.columns(2)
                                    gc1.image(image.resize(IMG_SIZE), caption="原图", use_column_width=True)
                                    gc2.image(superimposed_img, caption="AI 关注区域", use_column_width=True)
                                except Exception as e:
                                    st.warning("热力图生成失败")

                            st.markdown("---")
                            st.markdown("##### 💡 AI 认错了？请帮助我们纠正")
                            with st.form(key=f"feedback_form_{i}"):
                                correct_label = st.selectbox("请选择正确的植物品种：", list(plant_levels.keys()), key=f"label_{i}")
                                feedback_note = st.text_area("鉴别备注 / 错误原因说明（选填）：", key=f"note_{i}")
                                submitted = st.form_submit_button("提交纠错反馈")
                                if submitted:
                                    save_feedback(uf.name, predicted_class, correct_label, feedback_note)
                                    st.success("感谢反馈！数据已记录至云端数据库。")

# ================= 10. 路由渲染主画面 =================
if st.session_state['role'] == "admin" and st.session_state.get('admin_view') != 'recognize':
    if st.session_state['admin_view'] == 'data':
        st.markdown('<div class="hero-title">📊 全平台数据</div>', unsafe_allow_html=True)
        
        try:
            res_hist = supabase.table('history').select('*').order('timestamp', desc=True).execute()
            if res_hist.data:
                df_hist = pd.DataFrame(res_hist.data)
                df_hist = df_hist[["username", "timestamp", "predicted_class", "confidence", "location"]]
                df_hist.columns = ["使用用户", "识别时间", "识别结果", "置信度(%)", "GPS定位"]
                st.dataframe(df_hist, use_container_width=True, hide_index=True)
                
                st.markdown("---")
                st.markdown("#### 🔍 查看具体识别内容（点击展开）")
                for row in res_hist.data:
                    img_path = row.get("image_path", "")
                    title = f"🕒 {row.get('timestamp', '')} | 👤 {row.get('username', '')} | 🌱 {row.get('predicted_class', '')} | 置信度: {row.get('confidence', 0):.2f}%"
                    with st.expander(title):
                        c1, c2 = st.columns([1, 1.2], gap="large")
                        with c1:
                            if img_path and str(img_path).startswith("http"):
                                st.image(img_path, caption="识别图片", use_column_width=True)
                            elif img_path and os.path.exists(img_path):
                                st.image(img_path, caption="识别图片", use_column_width=True)
                            else:
                                st.warning("本地图片已丢失或不在云端临时存储中。")
                        with c2:
                            st.markdown(f"""
                                <div class="custom-card">
                                    <h3 style="margin-top:0; color: {title_color};">🌱 {row.get('predicted_class', '')}</h3>
                                    <p><b>使用用户：</b>{row.get('username', '')}</p>
                                    <p><b>识别时间：</b>{row.get('timestamp', '')}</p>
                                    <p><b>置信度：</b>{row.get('confidence', 0):.2f}%</p>
                                    <p><b>GPS定位：</b>{row.get('location', '无GPS信息')}</p>
                                </div>
                            """, unsafe_allow_html=True)
            else:
                st.info("暂无记录。")
        except Exception as e:
            st.warning(f"读取数据异常：{e}")
            
    elif st.session_state['admin_view'] == 'users':
        st.markdown('<div class="hero-title">👥 用户管理</div>', unsafe_allow_html=True)
        
        try:
            res_users = supabase.table('users').select('*').execute()
            if res_users.data:
                df_users = pd.DataFrame(res_users.data)
                df_users["已读公告数"] = df_users["read_messages"].apply(lambda x: len(x) if isinstance(x, list) else 0)
                df_users = df_users[["username", "role", "已读公告数"]]
                df_users.columns = ["账号名称", "身份", "已读公告数"]
                df_users["身份"] = df_users["身份"].map({"admin": "管理员", "expert": "专家", "user": "普通用户"})
                st.dataframe(df_users, use_container_width=True, hide_index=True)
            else:
                st.info("暂无用户数据。")
        except Exception as e:
            st.warning(f"读取用户数据异常：{e}")
        
    elif st.session_state['admin_view'] == 'notice':
        st.markdown('<div class="hero-title">📢 发布公告</div>', unsafe_allow_html=True)
        new_msg = st.text_area("输入系统公告（用户下次登录时会收到弹窗，且仅弹一次）")
        if st.button("🚀 发布公告"):
            if new_msg.strip():
                if save_message(new_msg.strip()):
                    st.success("公告已存入云端数据库！所有用户下次登录均会收到提示。")
                else:
                    st.error("公告保存失败，请检查网络。")
            else: st.warning("公告内容不能为空。")
            
    elif st.session_state['admin_view'] == 'feedback':
        st.markdown('<div class="hero-title">💡 专家纠错反馈记录</div>', unsafe_allow_html=True)
        
        try:
            res_fb = supabase.table('feedback').select('*').order('time', desc=True).execute()
            if res_fb.data:
                df_fb = pd.DataFrame(res_fb.data)
                st.dataframe(df_fb[["username", "image_name", "predicted", "corrected", "note", "time"]], use_container_width=True, hide_index=True)
            else:
                st.info("目前还没有收到专家的纠错反馈。")
        except Exception as e:
            st.warning(f"读取反馈数据异常：{e}")

else:
    if st.session_state['role'] == "admin":
        st.markdown('<div class="hero-title">🌿 管理员识别测试</div>', unsafe_allow_html=True)
    elif st.session_state['role'] == "expert":
        st.markdown('<div class="hero-title">🔬 植物专家工作台</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="hero-title">🌿 云南珍稀植物科普识别</div>', unsafe_allow_html=True)
        
    st.markdown('<div class="hero-subtitle">上传照片，获取鉴定结果与分析报告</div>', unsafe_allow_html=True)
    render_recognition_ui()
