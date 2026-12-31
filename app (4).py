import streamlit as st

st.title("Mini ATS Resume Checker")
name = st.text_input("Your name")
job = st.text_input("Job skills (comma se)").lower().split(",")
resume = st.text_input("Your skills (comma se)").lower().split(",")
if st.button("Check"):
    mine = []
    for skill in resume:
        mine.append(skill.strip())
    matched = []
    missing = []
    for skill in job:
        skill = skill.strip()
        if skill != "":
            if skill in mine:
                matched.append(skill)
            else:
                missing.append(skill)
    total = len(matched) + len(missing)
    if total > 0:
        score = len(matched) * 100 // total
        st.header(f"{name} Score: {score}/100")
        st.success(f"Matched: {matched}")
        st.error(f"Missing: {missing}")
