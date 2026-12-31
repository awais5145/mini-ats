import streamlit as st

st.markdown("<style>.stApp{background:linear-gradient(160deg,#4c1d95,#0f172a)}</style>", unsafe_allow_html=True)
st.title("🚀 Mini ATS Resume Checker")
st.caption("Apni skills check karein, job ke mutabiq ✨")
name = st.text_input("👤 Your name")
job = st.text_input("💼 Job skills (comma se)", placeholder="python, sql, git").lower().split(",")
resume = st.text_input("🛠️ Your skills (comma se)", placeholder="python, git").lower().split(",")
if st.button("🔍 Check Resume", type="primary", use_container_width=True):
    mine = []
    for skill in resume:
        mine.append(skill.strip())
    matched, missing = [], []
    for skill in job:
        if skill.strip() in mine and skill.strip():
            matched.append(skill.strip())
        elif skill.strip():
            missing.append(skill.strip())
    score = len(matched) * 100 // max(len(matched) + len(missing), 1)
    st.metric(f"🎯 {name} Score", f"{score}/100")
    st.progress(score)
    st.success("✅ Matched: " + ", ".join(matched))
    st.error("❌ Missing: " + ", ".join(missing))
    if score >= 80:
        st.balloons()
