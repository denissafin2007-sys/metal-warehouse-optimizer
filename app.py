
import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import linprog
from io import BytesIO

APP_NAME = "OptiMelt — Metal Charge Optimizer"

REQUIRED_COLUMNS = [
    "Lot ID", "Material", "Form", "Weight (kg)", "Cost (EUR/kg)",
    "Ni (%)", "Cr (%)", "Mo (%)", "Fe (%)", "Cu (%)", "Mn (%)", "Si (%)",
    "C (%)", "P (%)", "S (%)", "Co (%)", "W (%)", "Al (%)", "Ti (%)",
    "Nb (%)", "V (%)", "Comment"
]

CHEM_COLUMNS = [
    "Ni (%)", "Cr (%)", "Mo (%)", "Fe (%)", "Cu (%)", "Mn (%)", "Si (%)",
    "C (%)", "P (%)", "S (%)", "Co (%)", "W (%)", "Al (%)", "Ti (%)",
    "Nb (%)", "V (%)"
]

DEFAULT_GRADES = {
    "904L": {
        "Ni": (23.0, 28.0), "Cr": (19.0, 23.0), "Mo": (4.0, 5.0),
        "Cu": (1.0, 2.0), "C": (0.0, 0.02), "P": (0.0, 0.035), "S": (0.0, 0.020)
    },
    "316L": {
        "Ni": (10.0, 14.0), "Cr": (16.0, 18.0), "Mo": (2.0, 3.0),
        "C": (0.0, 0.03), "P": (0.0, 0.045), "S": (0.0, 0.030)
    },
    "304": {
        "Ni": (8.0, 10.5), "Cr": (18.0, 20.0),
        "C": (0.0, 0.08), "P": (0.0, 0.045), "S": (0.0, 0.030)
    }
}


def style_page():
    st.markdown(
        """
        <style>
        .main {background-color: #F8FAFC;}
        .block-container {padding-top: 1.5rem;}
        .hero {
            padding: 22px 26px;
            border-radius: 18px;
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #0E7490 100%);
            color: white;
            margin-bottom: 18px;
        }
        .hero h1 {
            margin: 0;
            font-size: 34px;
            letter-spacing: -0.5px;
        }
        .hero p {
            margin-top: 8px;
            opacity: 0.9;
            font-size: 16px;
        }
        .section-card {
            background: white;
            padding: 18px;
            border-radius: 16px;
            border: 1px solid #E2E8F0;
            margin-bottom: 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def validate_warehouse(df: pd.DataFrame):
    errors, warnings = [], []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in REQUIRED_COLUMNS]

    if missing:
        errors.append(f"Отсутствуют обязательные колонки: {', '.join(missing)}")
    if extra:
        warnings.append(f"Лишние колонки будут проигнорированы: {', '.join(extra)}")
        df = df[[c for c in df.columns if c in REQUIRED_COLUMNS]]

    if "Lot ID" in df.columns:
        if df["Lot ID"].isna().sum():
            errors.append("Есть строки без Lot ID.")
        if df["Lot ID"].duplicated().sum():
            errors.append("Есть повторяющиеся Lot ID.")

    numeric_columns = ["Weight (kg)", "Cost (EUR/kg)"] + CHEM_COLUMNS
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Weight (kg)" in df.columns and (df["Weight (kg)"] <= 0).any():
        errors.append("Вес должен быть больше 0.")

    if "Cost (EUR/kg)" in df.columns and (df["Cost (EUR/kg)"] < 0).any():
        errors.append("Цена не может быть отрицательной.")

    for col in CHEM_COLUMNS:
        if col in df.columns:
            bad = (df[col] < 0) | (df[col] > 100)
            if bad.any():
                errors.append(f"Химия {col} должна быть от 0 до 100%.")

    return df, errors, warnings


def weighted_average(df: pd.DataFrame, col: str):
    total_weight = df["Weight (kg)"].sum()
    if total_weight <= 0:
        return 0
    return (df[col].fillna(0) * df["Weight (kg)"]).sum() / total_weight


def optimize_charge(df: pd.DataFrame, required_kg: float, limits: dict):
    n = len(df)
    costs = df["Cost (EUR/kg)"].to_numpy(dtype=float)
    stock = df["Weight (kg)"].to_numpy(dtype=float)

    A_eq = [np.ones(n)]
    b_eq = [required_kg]
    A_ub, b_ub = [], []

    for element, bounds in limits.items():
        min_v, max_v = bounds
        col = f"{element} (%)"
        if col not in df.columns:
            continue
        chem_fraction = df[col].fillna(0).to_numpy(dtype=float) / 100.0

        if max_v is not None:
            A_ub.append(chem_fraction)
            b_ub.append((max_v / 100.0) * required_kg)
        if min_v is not None:
            A_ub.append(-chem_fraction)
            b_ub.append(-(min_v / 100.0) * required_kg)

    result = linprog(
        c=costs,
        A_ub=np.array(A_ub) if A_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=np.array(A_eq),
        b_eq=np.array(b_eq),
        bounds=[(0, s) for s in stock],
        method="highs",
    )

    if not result.success:
        return None, result.message

    used = df.copy()
    used["Use kg"] = result.x
    used = used[used["Use kg"] > 0.01].copy()
    used["Cost total EUR"] = used["Use kg"] * used["Cost (EUR/kg)"]

    final = {}
    for col in CHEM_COLUMNS:
        element = col.replace(" (%)", "")
        final[element] = (used[col].fillna(0) * used["Use kg"]).sum() / required_kg

    total_cost = used["Cost total EUR"].sum()
    return {
        "used": used,
        "final_chemistry": final,
        "total_cost": total_cost,
        "avg_cost": total_cost / required_kg,
    }, None


def make_excel_report(used, chem_df, summary):
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame([summary]).to_excel(writer, sheet_name="Summary", index=False)
        used.to_excel(writer, sheet_name="Recipe", index=False)
        chem_df.to_excel(writer, sheet_name="Chemistry", index=False)
    buffer.seek(0)
    return buffer


st.set_page_config(page_title=APP_NAME, layout="wide")
style_page()

st.markdown(
    f"""
    <div class="hero">
        <h1>{APP_NAME}</h1>
        <p>MVP v0.3: загрузка склада, создание заказа, подбор наиболее выгодной плавки и экспорт отчета.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Навигация")
    st.write("1. Загрузите склад")
    st.write("2. Создайте заказ")
    st.write("3. Рассчитайте плавку")
    st.divider()
    st.caption("Демо-версия для проверки бизнес-логики.")

uploaded = st.file_uploader("1. Загрузите Warehouse Excel файл", type=["xlsx"])

if uploaded is None:
    st.info("Загрузите файл склада по шаблону Warehouse_Template.xlsx.")
    st.stop()

try:
    df = pd.read_excel(uploaded, sheet_name="Warehouse")
except Exception:
    st.error("Не удалось прочитать лист Warehouse. Проверьте название листа.")
    st.stop()

df, errors, warnings = validate_warehouse(df)

for w in warnings:
    st.warning(w)

if errors:
    st.error("Файл не прошел проверку.")
    for e in errors:
        st.write("• " + e)
    st.stop()

st.success("Склад успешно загружен.")

total_weight = df["Weight (kg)"].sum()
total_cost = (df["Weight (kg)"] * df["Cost (EUR/kg)"]).sum()
avg_cost = total_cost / total_weight if total_weight else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Партий", f"{len(df):,}".replace(",", " "))
c2.metric("Общий вес, кг", f"{total_weight:,.0f}".replace(",", " "))
c3.metric("Стоимость склада, EUR", f"{total_cost:,.0f}".replace(",", " "))
c4.metric("Средняя себестоимость, EUR/kg", f"{avg_cost:,.2f}".replace(",", " "))

with st.expander("Показать склад"):
    st.dataframe(df, use_container_width=True)

st.subheader("Средневзвешенная химия склада")
chem_summary = []
for col in CHEM_COLUMNS:
    chem_summary.append({"Element": col.replace(" (%)", ""), "Average %": round(weighted_average(df, col), 4)})
st.dataframe(pd.DataFrame(chem_summary), use_container_width=True)

st.subheader("2. Создайте заказ / плавку")

left, right = st.columns(2)

with left:
    order_id = st.text_input("Order ID", value="ORDER-001")
    customer = st.text_input("Customer", value="Demo customer")
    grade = st.selectbox("Марка", ["904L", "316L", "304", "Custom"])
    required_kg = st.number_input("Требуемый вес плавки, кг", min_value=1.0, value=10000.0, step=100.0)
    sale_price = st.number_input("Цена продажи, EUR/kg", min_value=0.0, value=5.20, step=0.10)

with right:
    st.write("Диапазоны химии, %")
    selected_defaults = DEFAULT_GRADES.get(grade, {})
    limits = {}
    elements_to_show = ["Ni", "Cr", "Mo", "Cu", "C", "P", "S"]
    for el in elements_to_show:
        default_min, default_max = selected_defaults.get(el, (0.0, 100.0))
        col_a, col_b = st.columns(2)
        with col_a:
            min_v = st.number_input(f"{el} min", value=float(default_min), step=0.01, key=f"{el}_min")
        with col_b:
            max_v = st.number_input(f"{el} max", value=float(default_max), step=0.01, key=f"{el}_max")
        limits[el] = (min_v, max_v)

if required_kg > total_weight:
    st.error("Недостаточно металла на складе для такой плавки.")
    st.stop()

if st.button("3. Рассчитать оптимальную плавку", type="primary"):
    result, error = optimize_charge(df, required_kg, limits)

    if error:
        st.error("Не удалось найти комбинацию под заданные требования.")
        st.write(error)
        st.write("Попробуйте расширить диапазоны химии или уменьшить вес плавки.")
        st.stop()

    used = result["used"]
    revenue = required_kg * sale_price
    profit = revenue - result["total_cost"]

    st.success("Оптимальная плавка найдена.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Себестоимость, EUR", f"{result['total_cost']:,.0f}".replace(",", " "))
    m2.metric("Себестоимость, EUR/kg", f"{result['avg_cost']:,.2f}".replace(",", " "))
    m3.metric("Выручка, EUR", f"{revenue:,.0f}".replace(",", " "))
    m4.metric("Прибыль, EUR", f"{profit:,.0f}".replace(",", " "))

    st.subheader("Рецепт плавки")
    recipe_cols = ["Lot ID", "Material", "Form", "Use kg", "Cost (EUR/kg)", "Cost total EUR"] + CHEM_COLUMNS
    st.dataframe(used[recipe_cols], use_container_width=True)

    st.subheader("Итоговая химия")
    chem_rows = []
    for el, value in result["final_chemistry"].items():
        min_v, max_v = limits.get(el, (None, None))
        status = "OK"
        if min_v is not None and value < min_v:
            status = "LOW"
        if max_v is not None and value > max_v:
            status = "HIGH"
        chem_rows.append({
            "Element": el,
            "Final %": round(value, 4),
            "Min %": min_v,
            "Max %": max_v,
            "Status": status
        })
    chem_df = pd.DataFrame(chem_rows)
    st.dataframe(chem_df, use_container_width=True)

    summary = {
        "Order ID": order_id,
        "Customer": customer,
        "Grade": grade,
        "Required kg": required_kg,
        "Sale EUR/kg": sale_price,
        "Total cost EUR": result["total_cost"],
        "Avg cost EUR/kg": result["avg_cost"],
        "Revenue EUR": revenue,
        "Profit EUR": profit,
    }

    report = make_excel_report(used[recipe_cols], chem_df, summary)
    st.download_button(
        "Скачать отчет Excel",
        data=report,
        file_name=f"{order_id}_charge_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
