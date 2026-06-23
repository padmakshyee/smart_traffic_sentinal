"""
======================================================================
 SMART TRAFFIC SENTINEL - CUSTOMER READY STREAMLIT APP
 Fixed version with unique Streamlit widget keys.

 Features:
 - Single image analysis
 - Batch image analysis
 - Case management
 - Pending / Approved / Rejected / Manual Review status
 - Search records
 - PDF evidence report
 - CSV export
 - Dashboard
======================================================================

Run:
python -m streamlit run app.py
======================================================================
"""

import os
import re
import uuid
import pandas as pd
import streamlit as st
from PIL import Image
from datetime import datetime

from traffic_analyzer import TrafficMonitorSystem, Config
from case_manager import CaseManager
from pdf_report import generate_case_pdf


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Smart Traffic Sentinel",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CSS
# ============================================================
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #0f172a, #1e293b);
        padding: 28px;
        border-radius: 14px;
        border: 1px solid #334155;
        margin-bottom: 22px;
    }

    .main-header h1 {
        color: #38bdf8;
        margin: 0;
        font-size: 2.5rem;
    }

    .main-header p {
        color: #cbd5e1;
        margin-top: 10px;
        font-size: 1rem;
    }

    .safe-box {
        padding: 16px;
        background-color: #052e16;
        border-left: 6px solid #22c55e;
        border-radius: 8px;
        color: #dcfce7;
        margin-top: 12px;
    }

    .warning-box {
        padding: 16px;
        background-color: #451a03;
        border-left: 6px solid #f97316;
        border-radius: 8px;
        color: #ffedd5;
        margin-top: 12px;
    }

    .violation-box {
        padding: 16px;
        background-color: #450a0a;
        border-left: 6px solid #ef4444;
        border-radius: 8px;
        color: #fee2e2;
        margin-top: 12px;
    }

    .info-box {
        padding: 16px;
        background-color: #172554;
        border-left: 6px solid #3b82f6;
        border-radius: 8px;
        color: #dbeafe;
        margin-top: 12px;
    }

    .case-box {
        padding: 16px;
        background-color: #111827;
        border: 1px solid #374151;
        border-radius: 8px;
        color: #e5e7eb;
        margin-top: 12px;
    }

    .status-pending {
        color: #facc15;
        font-weight: bold;
    }

    .status-approved {
        color: #22c55e;
        font-weight: bold;
    }

    .status-rejected {
        color: #ef4444;
        font-weight: bold;
    }

    .status-manual {
        color: #38bdf8;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================
st.markdown(
    """
    <div class="main-header">
        <h1>🚦 Smart Traffic Sentinel</h1>
        <p>Customer-ready AI traffic violation review and evidence management system</p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# CACHE RESOURCES
# ============================================================
@st.cache_resource
def load_system():
    return TrafficMonitorSystem()


@st.cache_resource
def load_case_manager():
    return CaseManager()


case_db = load_case_manager()


# ============================================================
# SESSION STATE
# ============================================================
if "session_results" not in st.session_state:
    st.session_state.session_results = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "generated_pdfs" not in st.session_state:
    st.session_state.generated_pdfs = {}


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def safe_key(*parts):
    """
    Creates a safe unique key for Streamlit widgets.
    Prevents StreamlitDuplicateElementId errors.
    """

    raw = "_".join(str(p) for p in parts if p is not None)
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw)
    return cleaned[:220]


def get_temp_dir():
    temp_dir = getattr(
        Config,
        "TEMP_DIR",
        os.path.join(Config.BASE_OUTPUT_DIR, "temp")
    )
    os.makedirs(temp_dir, exist_ok=True)
    return temp_dir


def save_uploaded_file(uploaded_file):
    """
    Saves uploaded file to temporary folder and returns path.
    """

    temp_dir = get_temp_dir()
    file_ext = os.path.splitext(uploaded_file.name)[1]

    if not file_ext:
        file_ext = ".jpg"

    temp_name = f"{uuid.uuid4().hex}{file_ext}"
    temp_path = os.path.join(temp_dir, temp_name)

    uploaded_file.seek(0)
    image = Image.open(uploaded_file).convert("RGB")
    image.save(temp_path)

    return temp_path


def clean_plate_info(plate_info):
    """
    Customer-safe license plate display.

    Important:
    If OCR failed or backend returned simulated plate,
    do not display fake plate numbers to customers.
    """

    if not plate_info:
        return "NOT_DETECTED", 0.0

    raw_text = str(plate_info.get("raw_text", "")).upper()
    text = str(plate_info.get("text", "")).strip()
    confidence = float(plate_info.get("confidence", 0.0))

    if raw_text == "SIMULATED":
        return "NOT_READABLE", 0.0

    if not text:
        return "NOT_READABLE", 0.0

    if confidence < 0.50:
        return "LOW_CONFIDENCE", confidence

    return text, confidence


def create_cases_from_result(result):
    """
    Creates one database case per detected violation.
    """

    created_cases = []

    plate_text, plate_confidence = clean_plate_info(
        result.get("plate_info")
    )

    for violation in result.get("violations", []):
        vehicle = violation.get("vehicle", {})
        vehicle_type = vehicle.get("class", "unknown")

        case_id = (
            "CASE_"
            + datetime.now().strftime("%Y%m%d_%H%M%S_")
            + uuid.uuid4().hex[:6].upper()
        )

        case_data = {
            "case_id": case_id,
            "created_at": datetime.now().isoformat(),
            "image_name": result.get("image_name", ""),
            "source_image": result.get("image_path", ""),
            "evidence_path": result.get("evidence_path", ""),

            "violation_type": violation.get("type", ""),
            "description": violation.get("description", ""),
            "confidence": float(violation.get("confidence", 0.0)),

            "vehicle_type": vehicle_type,
            "plate_text": plate_text,
            "plate_confidence": plate_confidence,

            "status": "Pending Review",
            "reviewed_by": "",
            "review_notes": "",
            "reviewed_at": ""
        }

        case_db.create_case(case_data)
        created_cases.append(case_data)

    return created_cases


def display_analysis_result(result, created_cases=None, key_prefix="result"):
    """
    Displays AI result and evidence image.
    All download buttons have unique keys.
    """

    if created_cases is None:
        created_cases = []

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("🚗 Vehicles", result.get("vehicles_detected", 0))
    col2.metric("🚶 Persons", result.get("persons_detected", 0))
    col3.metric("🚦 Signals", result.get("traffic_lights_detected", 0))
    col4.metric("⚠️ Violations", result.get("violations_detected", 0))
    col5.metric("⏱️ Time", f"{result.get('processing_time', 0):.2f}s")

    plate_text, plate_confidence = clean_plate_info(result.get("plate_info"))

    st.markdown(
        f"""
        <div class="info-box">
            <h4>🔢 License Plate Result</h4>
            <p><b>Plate:</b> {plate_text}</p>
            <p><b>Confidence:</b> {plate_confidence:.0%}</p>
            <p><b>Note:</b> Fake/simulated plates are hidden for customer-safe use.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if result.get("violations"):
        st.subheader("⚠️ AI-Detected Possible Violations")

        for index, violation in enumerate(result["violations"]):
            violation_type = violation.get("type", "").replace("_", " ").upper()
            description = violation.get("description", "")
            confidence = float(violation.get("confidence", 0.0))

            st.markdown(
                f"""
                <div class="violation-box">
                    <h4>⚠️ {violation_type}</h4>
                    <p><b>Description:</b> {description}</p>
                    <p><b>Confidence:</b> {confidence:.0%}</p>
                    <p><b>Status:</b> Pending human review</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        if created_cases:
            st.success(f"{len(created_cases)} review case(s) created.")

            for case in created_cases:
                st.code(case["case_id"])

    else:
        st.markdown(
            """
            <div class="safe-box">
                <h4>✅ No Violation Detected</h4>
                <p>The current AI rules did not detect a traffic violation in this image.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    evidence_path = result.get("evidence_path")

    if evidence_path and os.path.exists(evidence_path):
        st.subheader("🖼️ Annotated Evidence")
        st.image(evidence_path, use_container_width=True)

        with open(evidence_path, "rb") as f:
            st.download_button(
                label="📥 Download Evidence Image",
                data=f.read(),
                file_name=os.path.basename(evidence_path),
                mime="image/jpeg",
                key=safe_key(
                    "download_evidence",
                    key_prefix,
                    result.get("image_name", ""),
                    evidence_path
                )
            )


def get_status_html(status):
    if status == "Approved":
        return '<span class="status-approved">Approved</span>'

    if status == "Rejected":
        return '<span class="status-rejected">Rejected</span>'

    if status == "Manual Review":
        return '<span class="status-manual">Manual Review</span>'

    return '<span class="status-pending">Pending Review</span>'


def show_case_summary(case):
    """
    Shows case summary card.
    """

    status_html = get_status_html(case.get("status", ""))

    st.markdown(
        f"""
        <div class="case-box">
            <h4>📄 Case ID: {case.get('case_id')}</h4>
            <p><b>Status:</b> {status_html}</p>
            <p><b>Violation:</b> {case.get('violation_type', '').replace('_', ' ').title()}</p>
            <p><b>Confidence:</b> {float(case.get('confidence', 0)):.0%}</p>
            <p><b>Vehicle Type:</b> {case.get('vehicle_type')}</p>
            <p><b>Plate:</b> {case.get('plate_text')}</p>
            <p><b>Created:</b> {case.get('created_at')}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_pdf_download(case, key_prefix):
    """
    Generates and renders PDF download button with unique key.
    """

    case_id = case["case_id"]

    if st.button(
        "📄 Generate PDF Report",
        key=safe_key("generate_pdf", key_prefix, case_id)
    ):
        latest_case = case_db.get_case(case_id)
        pdf_path = generate_case_pdf(latest_case)
        st.session_state.generated_pdfs[case_id] = pdf_path
        st.success("PDF report generated.")

    pdf_path = st.session_state.generated_pdfs.get(case_id)

    if pdf_path and os.path.exists(pdf_path):
        with open(pdf_path, "rb") as f:
            st.download_button(
                label="📥 Download PDF Report",
                data=f.read(),
                file_name=os.path.basename(pdf_path),
                mime="application/pdf",
                key=safe_key("download_pdf", key_prefix, case_id, pdf_path)
            )


def render_case_review(case, key_prefix):
    """
    Shows evidence, review fields and action buttons.
    All widgets use unique keys.
    """

    case_id = case["case_id"]

    show_case_summary(case)

    evidence_path = case.get("evidence_path", "")

    if evidence_path and os.path.exists(evidence_path):
        st.image(evidence_path, use_container_width=True)

        with open(evidence_path, "rb") as f:
            st.download_button(
                label="📥 Download Evidence Image",
                data=f.read(),
                file_name=os.path.basename(evidence_path),
                mime="image/jpeg",
                key=safe_key("case_evidence_download", key_prefix, case_id, evidence_path)
            )
    else:
        st.warning("Evidence image not found.")

    st.markdown("### Review Action")

    reviewer = st.text_input(
        "Reviewer Name",
        value=case.get("reviewed_by") or "Officer",
        key=safe_key("reviewer", key_prefix, case_id)
    )

    notes = st.text_area(
        "Review Notes",
        value=case.get("review_notes") or "",
        key=safe_key("notes", key_prefix, case_id)
    )

    action_col1, action_col2, action_col3, action_col4 = st.columns(4)

    with action_col1:
        if st.button(
            "✅ Approve",
            key=safe_key("approve", key_prefix, case_id)
        ):
            case_db.update_status(
                case_id,
                "Approved",
                reviewer,
                notes
            )
            st.success("Case approved.")
            st.rerun()

    with action_col2:
        if st.button(
            "❌ Reject",
            key=safe_key("reject", key_prefix, case_id)
        ):
            case_db.update_status(
                case_id,
                "Rejected",
                reviewer,
                notes
            )
            st.warning("Case rejected.")
            st.rerun()

    with action_col3:
        if st.button(
            "🔎 Manual Review",
            key=safe_key("manual_review", key_prefix, case_id)
        ):
            case_db.update_status(
                case_id,
                "Manual Review",
                reviewer,
                notes
            )
            st.info("Case marked for manual review.")
            st.rerun()

    with action_col4:
        render_pdf_download(case, key_prefix)


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.header("⚙️ System Control")

    st.info(
        "AI detects possible violations. Final approval should be done by a human reviewer."
    )

    stats = case_db.get_stats()

    st.markdown("---")
    st.metric("Total Cases", stats["total_cases"])
    st.metric("Pending Review", stats["pending"])
    st.metric("Approved", stats["approved"])
    st.metric("Rejected", stats["rejected"])
    st.metric("Manual Review", stats["manual_review"])

    st.markdown("---")
    st.subheader("📁 Storage")

    st.code(
        f"""
Database:
traffic_output/traffic_cases.db

Evidence:
{Config.EVIDENCE_DIR}

Reports:
traffic_output/pdf_reports
        """
    )

    st.markdown("---")

    if st.button("🧹 Clear Session Results", key="clear_session_results"):
        st.session_state.session_results = []
        st.session_state.last_result = None
        st.session_state.generated_pdfs = {}
        st.success("Session results cleared.")
        st.rerun()


# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📷 Analyze Image",
        "📁 Batch Processing",
        "🧑‍⚖️ Review Queue",
        "🔍 Search Records",
        "📊 Dashboard"
    ]
)


# ============================================================
# TAB 1: SINGLE IMAGE ANALYSIS
# ============================================================
with tab1:
    st.subheader("📷 Analyze Single Traffic Image")

    uploaded_file = st.file_uploader(
        "Upload a traffic image",
        type=["jpg", "jpeg", "png", "bmp"],
        key="single_image_uploader"
    )

    if uploaded_file:
        left, right = st.columns([1, 1])

        with left:
            st.markdown("### Original Image")
            uploaded_file.seek(0)
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, use_container_width=True)

        with right:
            st.markdown("### AI Processing")

            if st.button(
                "🚀 Analyze and Create Case",
                type="primary",
                key="single_analyze_button"
            ):
                with st.spinner("Processing image..."):
                    temp_path = save_uploaded_file(uploaded_file)

                    system = load_system()
                    result = system.process_image(temp_path)

                    created_cases = create_cases_from_result(result)

                    st.session_state.last_result = result
                    st.session_state.session_results.append(result)

                    display_analysis_result(
                        result,
                        created_cases,
                        key_prefix=safe_key("single", result.get("image_name", ""), uuid.uuid4().hex[:6])
                    )

    else:
        st.markdown(
            """
            <div class="info-box">
                <h4>Upload an image to begin</h4>
                <p>The system will detect vehicles, persons, traffic lights, license plates, and possible violations.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    if st.session_state.last_result:
        st.markdown("---")
        st.subheader("Last Processed Result")

        display_analysis_result(
            st.session_state.last_result,
            created_cases=[],
            key_prefix=safe_key(
                "last_result",
                st.session_state.last_result.get("image_name", ""),
                st.session_state.last_result.get("evidence_path", "")
            )
        )


# ============================================================
# TAB 2: BATCH PROCESSING
# ============================================================
with tab2:
    st.subheader("📁 Batch Processing")

    uploaded_files = st.file_uploader(
        "Upload multiple traffic images",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
        key="batch_image_uploader"
    )

    if uploaded_files:
        st.info(f"{len(uploaded_files)} image(s) selected.")

        if st.button(
            "🚀 Process Batch and Create Cases",
            type="primary",
            key="batch_process_button"
        ):
            system = load_system()

            progress = st.progress(0)
            status_text = st.empty()

            batch_results = []
            batch_cases = []

            for index, uploaded_file in enumerate(uploaded_files):
                status_text.write(
                    f"Processing {index + 1}/{len(uploaded_files)}: {uploaded_file.name}"
                )

                temp_path = save_uploaded_file(uploaded_file)
                result = system.process_image(temp_path)

                created_cases = create_cases_from_result(result)

                batch_results.append(result)
                batch_cases.extend(created_cases)

                st.session_state.session_results.append(result)

                progress.progress((index + 1) / len(uploaded_files))

            status_text.success("Batch processing completed.")
            st.success(f"{len(batch_cases)} case(s) created from batch.")

            st.markdown("---")
            st.subheader("Batch Summary")

            total_vehicles = sum(r.get("vehicles_detected", 0) for r in batch_results)
            total_persons = sum(r.get("persons_detected", 0) for r in batch_results)
            total_violations = sum(r.get("violations_detected", 0) for r in batch_results)
            avg_time = (
                sum(r.get("processing_time", 0) for r in batch_results)
                / max(1, len(batch_results))
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Vehicles", total_vehicles)
            c2.metric("Persons", total_persons)
            c3.metric("Violations", total_violations)
            c4.metric("Avg Time", f"{avg_time:.2f}s")

            st.markdown("---")

            for index, result in enumerate(batch_results):
                with st.expander(
                    f"{result.get('image_name', 'image')} | "
                    f"Violations: {result.get('violations_detected', 0)}"
                ):
                    display_analysis_result(
                        result,
                        created_cases=[],
                        key_prefix=safe_key(
                            "batch_result",
                            index,
                            result.get("image_name", ""),
                            result.get("evidence_path", "")
                        )
                    )
    else:
        st.info("Upload multiple images to process them in batch.")


# ============================================================
# TAB 3: REVIEW QUEUE
# ============================================================
with tab3:
    st.subheader("🧑‍⚖️ Human Review Queue")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:
        status_filter = st.selectbox(
            "Filter by Status",
            [
                "Pending Review",
                "Manual Review",
                "Approved",
                "Rejected",
                "All"
            ],
            key="review_status_filter"
        )

    with filter_col2:
        violation_types = ["All"] + case_db.get_all_violation_types()
        violation_filter = st.selectbox(
            "Filter by Violation Type",
            violation_types,
            key="review_violation_filter"
        )

    cases = case_db.get_cases(
        status=status_filter,
        violation_type=violation_filter
    )

    if not cases:
        st.info("No cases found for the selected filters.")
    else:
        st.success(f"{len(cases)} case(s) found.")

        for index, case in enumerate(cases):
            title = (
                f"{case['case_id']} | "
                f"{case['violation_type'].replace('_', ' ').title()} | "
                f"{case['status']}"
            )

            with st.expander(title):
                render_case_review(
                    case,
                    key_prefix=safe_key("review_queue", index, case["case_id"])
                )


# ============================================================
# TAB 4: SEARCH RECORDS
# ============================================================
with tab4:
    st.subheader("🔍 Search Violation Records")

    search_col1, search_col2, search_col3 = st.columns(3)

    with search_col1:
        plate_query = st.text_input(
            "Search License Plate",
            key="search_plate_query"
        )

    with search_col2:
        search_status = st.selectbox(
            "Status",
            [
                "All",
                "Pending Review",
                "Manual Review",
                "Approved",
                "Rejected"
            ],
            key="search_status_filter"
        )

    with search_col3:
        search_violation_types = ["All"] + case_db.get_all_violation_types()
        search_violation = st.selectbox(
            "Violation Type",
            search_violation_types,
            key="search_violation_filter"
        )

    search_results = case_db.get_cases(
        status=search_status,
        plate_query=plate_query,
        violation_type=search_violation
    )

    if not search_results:
        st.info("No matching records found.")
    else:
        st.success(f"{len(search_results)} record(s) found.")

        df = pd.DataFrame(search_results)

        display_cols = [
            "case_id",
            "created_at",
            "violation_type",
            "confidence",
            "plate_text",
            "status",
            "reviewed_by",
            "reviewed_at"
        ]

        available_cols = [c for c in display_cols if c in df.columns]

        st.dataframe(
            df[available_cols],
            use_container_width=True
        )

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Search Results CSV",
            data=csv_data,
            file_name="traffic_violation_search_results.csv",
            mime="text/csv",
            key=safe_key(
                "download_search_csv",
                search_status,
                search_violation,
                plate_query,
                len(search_results)
            )
        )

        st.markdown("---")
        st.subheader("Record Details")

        for index, case in enumerate(search_results):
            with st.expander(
                f"{case['case_id']} | {case['status']}"
            ):
                show_case_summary(case)

                evidence_path = case.get("evidence_path", "")

                if evidence_path and os.path.exists(evidence_path):
                    st.image(evidence_path, use_container_width=True)

                    with open(evidence_path, "rb") as f:
                        st.download_button(
                            "📥 Download Evidence Image",
                            data=f.read(),
                            file_name=os.path.basename(evidence_path),
                            mime="image/jpeg",
                            key=safe_key(
                                "search_evidence_download",
                                index,
                                case["case_id"],
                                evidence_path
                            )
                        )

                render_pdf_download(
                    case,
                    key_prefix=safe_key("search_record", index, case["case_id"])
                )


# ============================================================
# TAB 5: DASHBOARD
# ============================================================
with tab5:
    st.subheader("📊 Customer Dashboard")

    stats = case_db.get_stats()

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Total Cases", stats["total_cases"])
    c2.metric("Pending", stats["pending"])
    c3.metric("Approved", stats["approved"])
    c4.metric("Rejected", stats["rejected"])
    c5.metric("Manual Review", stats["manual_review"])

    st.markdown("---")

    all_cases = case_db.get_cases(status="All", limit=5000)

    if not all_cases:
        st.info("No cases available yet. Analyze images first.")
    else:
        df = pd.DataFrame(all_cases)

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.markdown("### Violations by Type")

            if "violation_type" in df.columns:
                violation_counts = df["violation_type"].value_counts()
                st.bar_chart(violation_counts)

        with chart_col2:
            st.markdown("### Cases by Status")

            if "status" in df.columns:
                status_counts = df["status"].value_counts()
                st.bar_chart(status_counts)

        st.markdown("---")
        st.markdown("### Complete Case Database")

        st.dataframe(df, use_container_width=True)

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Full Case Database CSV",
            data=csv_data,
            file_name="all_traffic_cases.csv",
            mime="text/csv",
            key=safe_key("download_full_case_database_csv", len(df))
        )


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")

st.caption(
    "Smart Traffic Sentinel | AI-assisted enforcement support system. "
    "Final violation decision must be verified by an authorized human reviewer."
)