"""
outline_color_extractor_webapp.py
🎨 HSV 기반 색상 추출기 (Streamlit 버전)
- 색상 선택기 사용 (st.color_picker)
- 유사 색상 자동 감지 및 추출 (OpenCV + HSV)
- 미리보기 / 다중 파일 업로드 / ZIP 다운로드 지원
"""

import streamlit as st
from PIL import Image
import numpy as np
import cv2
import io
import zipfile

# -------------------------------
# 색상 추출 함수 (기존 로직 유지)
# -------------------------------
def extract_color_area(pil_img, selected_rgb, hue_tolerance=15, thickness=2,
                       sv_min_sat=40, sv_min_val=40, auto_thickness=False):
    rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    sel_arr = np.uint8([[[selected_rgb[0], selected_rgb[1], selected_rgb[2]]]])
    sel_hsv = cv2.cvtColor(sel_arr, cv2.COLOR_RGB2HSV)[0, 0]
    sel_h = int(sel_hsv[0])

    low_h = sel_h - hue_tolerance
    high_h = sel_h + hue_tolerance

    if low_h < 0:
        lower1 = np.array([0, sv_min_sat, sv_min_val])
        upper1 = np.array([high_h, 255, 255])
        lower2 = np.array([180 + low_h, sv_min_sat, sv_min_val])
        upper2 = np.array([179, 255, 255])
        mask = cv2.bitwise_or(cv2.inRange(hsv, lower1, upper1),
                              cv2.inRange(hsv, lower2, upper2))
    elif high_h > 179:
        lower1 = np.array([low_h, sv_min_sat, sv_min_val])
        upper1 = np.array([179, 255, 255])
        lower2 = np.array([0, sv_min_sat, sv_min_val])
        upper2 = np.array([high_h - 180, 255, 255])
        mask = cv2.bitwise_or(cv2.inRange(hsv, lower1, upper1),
                              cv2.inRange(hsv, lower2, upper2))
    else:
        lower = np.array([low_h, sv_min_sat, sv_min_val])
        upper = np.array([high_h, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)

    # 자동 두께 조절
    if auto_thickness:
        h_img, w_img = mask.shape
        longest = max(h_img, w_img)
        thickness = max(1, min(20, int(longest / 400)))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (max(1, thickness), max(1, thickness)))
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    if thickness > 1:
        clean = cv2.dilate(clean, kernel, iterations=1)

    result_rgb = np.where(clean[..., None] > 0, rgb, 0).astype(np.uint8)
    result_alpha = np.where(clean > 0, 255, 0).astype(np.uint8)
    result = np.dstack((result_rgb, result_alpha))
    return Image.fromarray(result)

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="🎨 색상 추출 도구", layout="wide")
st.title("🎨 HSV 기반 색상 추출 도구 (웹 버전)")

st.write("원하는 색상을 선택하고 이미지를 업로드하면, "
         "해당 색상과 유사한 부분만 추출된 결과를 볼 수 있습니다.")

# --- 옵션 영역 ---
col1, col2, col3 = st.columns(3)
with col1:
    color = st.color_picker("색상 선택", "#ff0000")
    selected_rgb = tuple(int(color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
with col2:
    hue_tol = st.slider("Hue 범위 (±)", 0, 90, 15)
    thickness = st.slider("두께", 1, 20, 2)
with col3:
    min_sat = st.slider("최소 채도", 0, 255, 40)
    min_val = st.slider("최소 명도", 0, 255, 40)
    auto_thickness = st.checkbox("자동 두께 조절", False)

# --- 파일 업로드 ---
uploaded_files = st.file_uploader("이미지를 업로드하세요 (여러 개 가능)",
                                  type=["png", "jpg", "jpeg", "bmp"],
                                  accept_multiple_files=True)

if uploaded_files:
    results = []
    for file in uploaded_files:
        pil_img = Image.open(file).convert("RGBA")
        result = extract_color_area(pil_img, selected_rgb,
                                    hue_tol, thickness,
                                    min_sat, min_val, auto_thickness)
        results.append((file.name, pil_img, result))

    st.subheader("🔍 미리보기")
    for name, orig, out in results:
        col1, col2 = st.columns(2)
        with col1:
            st.image(orig, caption=f"원본: {name}", use_container_width=True)
        with col2:
            st.image(out, caption=f"추출 결과: {name}", use_container_width=True)

    # --- ZIP 다운로드 ---
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name, _, out in results:
            buf = io.BytesIO()
            out.save(buf, format="PNG")
            z.writestr(name.replace(".", "_result."), buf.getvalue())
    zip_buffer.seek(0)
    st.download_button(
        "💾 결과 ZIP 다운로드",
        data=zip_buffer,
        file_name="color_extract_results.zip",
        mime="application/zip"
    )
else:
    st.info("왼쪽에서 색상을 선택하고 이미지를 업로드하세요.")