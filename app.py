# -*- coding: utf-8 -*-
"""
ANALYSIS AI - محلل إحصائي آلي بالعربية (بديل مبسط لـ SPSS)
التشغيل:  streamlit run app.py

أقسام الملف:
  1) القراءة والتصنيف   2) الاختبارات الثنائية   3) النماذج متعددة المتغيرات
  4) الجداول والتصدير   5) الواجهة
"""
import hashlib
import html
import io
import itertools
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ALPHA = 0.05
SCALE, NOMINAL, ORDINAL = "Scale / كمي", "Nominal / اسمي", "Ordinal / ترتيبي"
LEVELS = [SCALE, NOMINAL, ORDINAL]
DESIGNS = ["Cross-sectional / مقطعية", "Case-Control / حالة وشاهد",
           "Experimental / تجريبية", "Correlational / ارتباطية"]

# ترتيبات شائعة للفئات النصية (من الأدنى إلى الأعلى)
KNOWN_ORDERS = [
    ["ضعيف", "مقبول", "متوسط", "جيد", "جيد جدا", "ممتاز"],
    ["منخفض", "متوسط", "مرتفع", "عالي"],
    ["قليل", "متوسط", "كثير"],
    ["لا اوافق بشدة", "لا اوافق", "محايد", "اوافق", "اوافق بشدة"],
    ["غير موافق بشدة", "غير موافق", "محايد", "موافق", "موافق بشدة"],
    ["ابدا", "نادرا", "احيانا", "غالبا", "دائما"],
    ["امي", "يقرا ويكتب", "ابتدائية", "متوسطة", "اعدادية", "دبلوم", "بكالوريوس", "ماجستير", "دكتوراه"],
    ["low", "medium", "moderate", "high"],
    ["poor", "fair", "good", "very good", "excellent"],
    ["strongly disagree", "disagree", "neutral", "agree", "strongly agree"],
    ["never", "rarely", "sometimes", "often", "always"],
]
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")


# ───────────────────────── 1) القراءة والتصنيف ─────────────────────────
def norm(text):
    """توحيد الكتابة العربية للمقارنة (الهمزات، التنوين، المسافات)."""
    text = str(text).strip().lower()
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ً", ""), ("ـ", "")):
        text = text.replace(a, b)
    return " ".join(text.split())


def clean_data(df):
    """تنظيف الأعمدة: أسماء فريدة، حذف الفارغ، تحويل الأرقام المكتوبة كنص."""
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    names, seen = [], set()
    for col in df.columns:
        base = str(col).strip() or "عمود"
        name, i = base, 2
        while name in seen:
            name, i = f"{base}_{i}", i + 1
        seen.add(name)
        names.append(name)
    df.columns = names
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        text = df[col].map(lambda v: v if pd.isna(v) else str(v).strip())
        text = text.mask(text.isin(["", "-", "NA", "N/A", "na", "nan", "None"]))
        numbers = pd.to_numeric(text.map(lambda v: v if pd.isna(v) else v.translate(ARABIC_DIGITS)),
                                errors="coerce")
        df[col] = numbers if numbers.notna().sum() == text.notna().sum() else text
    return df


def read_file(name, content, sheet=None):
    """قراءة xlsx أو csv (مع دعم ترميز ويندوز العربي)."""
    if name.lower().endswith(".csv"):
        for encoding in ("utf-8-sig", "cp1256", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(content), sep=None, engine="python", encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
    else:
        df = pd.read_excel(io.BytesIO(content), sheet_name=sheet or 0)
    return clean_data(df)


def known_order(values):
    """يرجع الفئات مرتبة إذا كانت من سلم معروف، وإلا None."""
    for order in KNOWN_ORDERS:
        keys = [norm(o) for o in order]
        if values and all(norm(v) in keys for v in values):
            return sorted(values, key=lambda v: keys.index(norm(v)))
    return None


def classify(df):
    """تصنيف كل عمود مثل Variable View في SPSS."""
    rows = []
    for col in df.columns:
        s = df[col].dropna()
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        unique = list(s.unique())
        order, note = "", ""
        looks_id = norm(col) in {"id", "ت", "رقم", "no", "no.", "serial", "الرقم", "التسلسل", "اسم", "الاسم", "name"}
        if len(unique) <= 1:
            level, note = NOMINAL, "قيمة ثابتة: لا يصلح للتحليل"
        elif looks_id and len(unique) == len(s):
            level, note = NOMINAL, "معرّف: لا يصلح للتحليل"
        elif numeric:
            integers = bool(np.all(np.mod(s.astype(float), 1) == 0))
            if len(unique) == 2:
                level = NOMINAL
            elif integers and len(unique) <= 7:
                level, note = ORDINAL, "تأكد: إذا كانت أرقام رموزاً لمجموعات اجعلها اسمي"
            else:
                level = SCALE
        else:
            ordered = known_order(unique)
            if ordered and len(unique) >= 3:
                level, order = ORDINAL, "، ".join(map(str, ordered))
            else:
                level = NOMINAL
                if len(unique) > 20:
                    note = "فئات كثيرة جداً: راجع العمود"
        rows.append({"المتغير": col, "نوع البيانات": "Numeric" if numeric else "String",
                     "مستوى القياس": level, "ترتيب الفئات": order, "عدد القيم المختلفة": len(unique),
                     "القيم المفقودة": int(df[col].isna().sum()), "ملاحظة": note})
    return pd.DataFrame(rows)


def prepare(df, meta):
    """يحول البيانات حسب مستوى القياس الذي أكده المستخدم.

    يرجع: البيانات الجاهزة، قاموس المستويات، قاموس ترتيب الفئات، قائمة تنبيهات.
    """
    data, levels, orders, notes = pd.DataFrame(index=df.index), {}, {}, []
    for _, row in meta.iterrows():
        col, level = row["المتغير"], row["مستوى القياس"]
        s = df[col]
        text = row.get("ترتيب الفئات")
        custom = [x.strip() for x in str("" if pd.isna(text) else text).replace("،", ",").split(",") if x.strip()]
        if level == SCALE:
            num = pd.to_numeric(s, errors="coerce")
            if num.notna().sum() < s.notna().sum():
                notes.append(f"«{col}»: صُنف كمي لكنه يحتوي نصوصاً، وعوملت النصوص كقيم مفقودة.")
            data[col] = num.astype(float)
        else:
            labels = s.map(lambda v: np.nan if pd.isna(v) else
                           (str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v)))
            found = list(pd.unique(labels.dropna()))
            try:
                found = sorted(found, key=float)
            except ValueError:
                found = sorted(found)
            if level == ORDINAL:
                if custom and set(found) <= set(custom):
                    found = [c for c in custom if c in found]
                elif known_order(found):
                    found = known_order(found)
                elif not all(x.replace(".", "", 1).lstrip("-").isdigit() for x in found):
                    notes.append(f"«{col}»: ترتيبي بدون ترتيب معروف. اكتب الترتيب من الأدنى للأعلى في عمود «ترتيب الفئات».")
            data[col] = labels
            orders[col] = found
        levels[col] = level
    return data, levels, orders, notes


def impute(data, levels, columns):
    """تعويض المفقود (اختياري): وسيط للكمي، ومنوال للفئوي."""
    data, log = data.copy(), []
    for col in columns:
        n = int(data[col].isna().sum())
        if n == 0 or data[col].notna().sum() == 0:
            continue
        value = data[col].median() if levels[col] == SCALE else data[col].mode().iloc[0]
        data[col] = data[col].fillna(value)
        log.append(f"«{col}»: عُوضت {n} قيمة مفقودة بالقيمة {value}.")
    return data, log


# ───────────────────────── 2) الاختبارات الثنائية ─────────────────────────
def is_normal(x):
    """Shapiro-Wilk، مع التساهل في العينات الكبيرة قليلة الالتواء."""
    x = np.asarray(x, float)
    if len(x) < 3 or np.ptp(x) == 0:
        return False
    if len(x) >= 100 and abs(stats.skew(x)) < 1:
        return True
    return stats.shapiro(x).pvalue >= ALPHA


def strength(kind, value):
    """وصف حجم الأثر وتحويله لمقياس تقريبي موحد (شبيه بـ r) لأجل الترتيب."""
    v = abs(value)
    if kind == "d":
        cuts, common = (0.2, 0.5, 0.8), v / np.sqrt(v ** 2 + 4)
    elif kind in ("eta2", "epsilon2"):
        cuts, common = (0.01, 0.06, 0.14), np.sqrt(max(value, 0))
    else:  # r, rank-biserial, Cramér's V
        cuts, common = (0.1, 0.3, 0.5), v
    label = ["ضئيل جداً", "صغير", "متوسط", "كبير"][sum(v >= c for c in cuts)]
    return label, float(min(common, 1.0))


def welch_anova(groups):
    k = len(groups)
    n = np.array([len(g) for g in groups], float)
    means = np.array([g.mean() for g in groups])
    w = n / np.array([g.var(ddof=1) for g in groups])
    grand = np.sum(w * means) / w.sum()
    tmp = np.sum((1 - w / w.sum()) ** 2 / (n - 1))
    f = (np.sum(w * (means - grand) ** 2) / (k - 1)) / (1 + 2 * (k - 2) * tmp / (k ** 2 - 1))
    df2 = (k ** 2 - 1) / (3 * tmp)
    return f, stats.f.sf(f, k - 1, df2)


def compare_groups(d, y, g, order, y_is_ordinal):
    """مقارنة متغير كمي/رتبي y بين فئات g."""
    names = [c for c in order if (d[g] == c).any()]
    groups = [d.loc[d[g] == c, y].to_numpy(float) for c in names]
    small = [n for n, x in zip(names, groups) if len(x) < 2]
    names = [n for n in names if n not in small]
    groups = [d.loc[d[g] == c, y].to_numpy(float) for c in names]
    if len(groups) < 2:
        raise ValueError("يلزم مجموعتان على الأقل، في كل منهما حالتان فأكثر")
    if len(groups) > 15:
        raise ValueError("عدد الفئات أكبر من 15؛ ادمج الفئات أو غيّر مستوى القياس")
    if np.ptp(np.concatenate(groups)) == 0:
        raise ValueError("المتغير ثابت في كل الحالات")

    parametric = not y_is_ordinal and all(is_normal(x) for x in groups)
    equal_var = stats.levene(*groups).pvalue >= ALPHA if parametric else True
    k, n = len(groups), sum(map(len, groups))
    posthoc = []

    if k == 2:
        a, b = groups
        if parametric:
            res = stats.ttest_ind(a, b, equal_var=equal_var)
            test = "Independent Samples T-Test" + ("" if equal_var else " (Welch)")
            stat_name, stat_val, p = "t", res.statistic, res.pvalue
            sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (n - 2))
            effect_name, kind, effect = "Cohen's d", "d", (a.mean() - b.mean()) / sp
        else:
            res = stats.mannwhitneyu(a, b, alternative="two-sided")
            test, stat_name, stat_val, p = "Mann-Whitney U", "U", res.statistic, res.pvalue
            effect_name, kind, effect = "Rank-biserial r", "r", 2 * res.statistic / (len(a) * len(b)) - 1
    else:
        if parametric:
            if equal_var:
                stat_val, p = stats.f_oneway(*groups)
                test = "One-Way ANOVA"
            else:
                stat_val, p = welch_anova(groups)
                test = "Welch ANOVA"
            stat_name = "F"
            allv = np.concatenate(groups)
            between = sum(len(x) * (x.mean() - allv.mean()) ** 2 for x in groups)
            effect_name, kind, effect = "Eta²", "eta2", between / np.sum((allv - allv.mean()) ** 2)
        else:
            stat_val, p = stats.kruskal(*groups)
            test, stat_name = "Kruskal-Wallis", "H"
            effect_name, kind, effect = "Epsilon²", "epsilon2", stat_val / (n - 1)
        if p < ALPHA:  # المقارنات البعدية
            pairs = list(itertools.combinations(range(k), 2))
            if parametric:
                hsd = stats.tukey_hsd(*groups, equal_var=equal_var)
                method = "Tukey HSD" if equal_var else "Games-Howell"
                values = [hsd.pvalue[i, j] for i, j in pairs]
            else:
                method = "Mann-Whitney + Bonferroni"
                values = [min(1, stats.mannwhitneyu(groups[i], groups[j]).pvalue * len(pairs)) for i, j in pairs]
            posthoc = [{"المتغير": f"{y} حسب {g}", "المقارنة": f"{names[i]} × {names[j]}",
                        "الطريقة": method, "p المعدلة": float(v), "دال؟": "نعم" if v < ALPHA else "لا"}
                       for (i, j), v in zip(pairs, values)]

    if parametric:
        summary = "؛ ".join(f"{nm}: المتوسط {x.mean():.2f} ± {x.std(ddof=1):.2f} (n={len(x)})"
                           for nm, x in zip(names, groups))
    else:
        summary = "؛ ".join(f"{nm}: الوسيط {np.median(x):.2f} (n={len(x)})" for nm, x in zip(names, groups))
    warn = f"استُبعدت فئات بحالة واحدة: {'، '.join(map(str, small))}. " if small else ""
    return dict(test=test, stat_name=stat_name, stat=stat_val, p=p, effect_name=effect_name,
                kind=kind, effect=effect, n=n, detail=summary, warn=warn, posthoc=posthoc)


def correlate(d, x, y, ordinal):
    a, b = d[x].to_numpy(float), d[y].to_numpy(float)
    if len(a) < 4 or np.ptp(a) == 0 or np.ptp(b) == 0:
        raise ValueError("بيانات غير كافية أو متغير ثابت")
    if not ordinal and is_normal(a) and is_normal(b):
        res = stats.pearsonr(a, b)
        test, stat_name = "Pearson Correlation", "r"
    else:
        res = stats.spearmanr(a, b)
        test, stat_name = "Spearman Correlation", "rho"
    detail = "علاقة " + ("طردية" if res.statistic > 0 else "عكسية")
    if not ordinal:
        line = stats.linregress(a, b)
        detail += f"؛ الانحدار الخطي: {y} = {line.intercept:.3f} + ({line.slope:.3f}) × {x}، R² = {line.rvalue ** 2:.3f}"
    return dict(test=test, stat_name=stat_name, stat=res.statistic, p=res.pvalue, effect_name=stat_name,
                kind="r", effect=res.statistic, n=len(a), detail=detail, warn="", posthoc=[])


def chi_square(d, x, y):
    table = pd.crosstab(d[x], d[y])
    r, c = table.shape
    if r < 2 or c < 2:
        raise ValueError("يلزم فئتان على الأقل في كل متغير")
    if r > 15 or c > 15:
        raise ValueError("عدد الفئات أكبر من 15")
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    n = int(table.to_numpy().sum())
    v = float(np.sqrt(chi2 / (n * (min(r, c) - 1))))
    test, stat_name, stat_val, warn = "Chi-Square", "χ²", chi2, ""
    sparse = (expected < 5).mean() > 0.2 or expected.min() < 1
    if sparse and (r, c) == (2, 2):
        p = stats.fisher_exact(table.to_numpy())[1]
        test = "Fisher's Exact Test"
        warn = "استُخدم فيشر لأن التكرارات المتوقعة صغيرة. "
    elif sparse:
        method = stats.PermutationMethod(n_resamples=9999, rng=np.random.default_rng(1))
        p = stats.chi2_contingency(table, correction=False, method=method).pvalue
        test = "Chi-Square (Monte Carlo)"
        warn = "التكرارات المتوقعة صغيرة فحُسبت p بالمحاكاة. "
    detail = f"df = {dof}"
    if (r, c) == (2, 2):
        t = table.to_numpy(float)
        if (t == 0).any():
            t += 0.5
        odds = t[0, 0] * t[1, 1] / (t[0, 1] * t[1, 0])
        se = np.sqrt((1 / t).sum())
        detail += (f"؛ OR = {odds:.2f} (95% CI {odds * np.exp(-1.96 * se):.2f} - {odds * np.exp(1.96 * se):.2f})"
                   f" لفئة «{table.columns[0]}» عند «{table.index[0]}» مقارنة بـ «{table.index[1]}»")
    return dict(test=test, stat_name=stat_name, stat=stat_val, p=p, effect_name="Cramér's V",
                kind="r", effect=v, n=n, detail=detail, warn=warn, posthoc=[])


def analyze_pair(data, levels, orders, dv, iv):
    """قاعدة اختيار الاختبار حسب مستوى القياس للمتغيرين."""
    d = data[[dv, iv]].dropna().copy()
    ld, li = levels[dv], levels[iv]
    if ld == NOMINAL and li == NOMINAL:
        return chi_square(d, iv, dv)
    # الترتيبي يتحول إلى رتب 1، 2، 3 حسب ترتيب الفئات
    for col in (dv, iv):
        if levels[col] == ORDINAL:
            d[col] = d[col].map({c: i + 1 for i, c in enumerate(orders[col])})
    if li == NOMINAL:                       # المستقل يحدد المجموعات
        return compare_groups(d, dv, iv, orders[iv], ld == ORDINAL)
    if ld == NOMINAL:                       # التابع يحدد المجموعات
        return compare_groups(d, iv, dv, orders[dv], li == ORDINAL)
    return correlate(d, iv, dv, ORDINAL in (ld, li))


def run_analysis(data, levels, orders, dv, ivs):
    """يشغّل الاختبار المناسب لكل متغير مستقل ويرتب النتائج."""
    rows, posthoc, errors = [], [], []
    for iv in ivs:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = analyze_pair(data, levels, orders, dv, iv)
            if not np.isfinite(r["p"]):
                raise ValueError("تعذر حساب قيمة p (تباين صفري أو بيانات غير كافية)")
        except Exception as exc:  # خطأ في متغير واحد لا يوقف الباقي
            errors.append(f"«{iv}»: {exc}")
            continue
        label, common = strength(r["kind"], r["effect"])
        significant = r["p"] < ALPHA
        p_text = "p < 0.001" if r["p"] < 0.001 else f"p = {r['p']:.3f}"
        if r["test"].startswith(("Pearson", "Spearman", "Chi", "Fisher")):
            what = f"علاقة ذات دلالة إحصائية بين «{iv}» و«{dv}»"
        else:
            what = f"فرق ذو دلالة إحصائية مرتبط بالمتغيرين «{iv}» و«{dv}»"
        sentence = (f"توجد {what} ({p_text})، وحجم الأثر {label}." if significant
                    else f"لم تظهر {what} ({p_text}).")
        rows.append({"المتغير المستقل": iv, "الاختبار": r["test"], "الإحصاءة": r["stat_name"],
                     "قيمة الإحصاءة": float(r["stat"]), "p-value": float(r["p"]), "دال؟": "نعم" if significant else "لا",
                     "مقياس الأثر": r["effect_name"], "حجم الأثر": float(r["effect"]), "قوة الأثر": label,
                     "الأثر الموحد": common, "n": r["n"], "التفسير": r["warn"] + sentence,
                     "تفاصيل": r["detail"]})
        posthoc += r["posthoc"]
    result = pd.DataFrame(rows)
    if not result.empty:
        # تصحيح Holm للمقارنات المتعددة
        order = np.argsort(result["p-value"].to_numpy())
        m = len(order)
        adj = np.maximum.accumulate((m - np.arange(m)) * result["p-value"].to_numpy()[order]).clip(max=1)
        result.loc[order, "p (Holm)"] = adj
        result = result.sort_values(["دال؟", "الأثر الموحد", "p-value"],
                                    key=lambda s: s.map({"نعم": 0, "لا": 1}) if s.name == "دال؟"
                                    else (-s if s.name == "الأثر الموحد" else s)).reset_index(drop=True)
        result.insert(0, "الترتيب", range(1, m + 1))
    return result, pd.DataFrame(posthoc), errors


# ───────────────────────── 3) النماذج متعددة المتغيرات ─────────────────────────
def design_matrix(d, levels, orders, ivs):
    """ترميز المتغيرات: الكمي كما هو، الترتيبي رتب، الاسمي متغيرات وهمية."""
    parts = {}
    for iv in ivs:
        if levels[iv] == SCALE:
            parts[iv] = d[iv].astype(float)
        elif levels[iv] == ORDINAL:
            parts[f"{iv} (رتبة)"] = d[iv].map({c: i + 1 for i, c in enumerate(orders[iv])}).astype(float)
        else:
            cats = [c for c in orders[iv] if (d[iv] == c).any()]
            if len(cats) > 15:
                raise ValueError(f"«{iv}» فيه فئات أكثر من 15")
            for c in cats[1:]:
                parts[f"{iv}: {c} (مقابل {cats[0]})"] = (d[iv] == c).astype(float)
    return pd.DataFrame(parts, index=d.index)


def fit_logistic(X, y):
    """انحدار لوجستي غير منظّم (Newton-Raphson) كما في SPSS، مع أخطاء معيارية."""
    mean, sd = X.mean(0), X.std(0)
    Z = np.column_stack([np.ones(len(X)), (X - mean) / sd])
    beta = np.zeros(Z.shape[1])
    for _ in range(50):
        prob = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
        info = Z.T @ (Z * (prob * (1 - prob))[:, None])
        step = np.linalg.solve(info, Z.T @ (y - prob))
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    else:
        raise ValueError("النموذج لم يتقارب (فصل تام محتمل بين المجموعتين)")
    if np.abs(beta[1:]).max() > 12:
        raise ValueError("معاملات غير منطقية (فصل تام محتمل بين المجموعتين)")
    # إرجاع المعاملات إلى الوحدات الأصلية
    T = np.eye(len(beta))
    T[1:, 1:] = np.diag(1 / sd)
    T[0, 1:] = -mean / sd
    cov = T @ np.linalg.inv(info) @ T.T
    return T @ beta, np.sqrt(np.diag(cov))


def regression_model(data, levels, orders, dv, ivs):
    """لوجستي إذا التابع ثنائي، وخطي متعدد إذا كمي. يرجع (جدول، ملخص)."""
    d = data[[dv] + ivs].dropna()
    binary = levels[dv] != SCALE and d[dv].nunique() == 2
    if levels[dv] != SCALE and not binary:
        return None, "الانحدار متاح هنا للتابع الكمي أو الثنائي فقط؛ اعتمد ترتيب الأهمية أدناه."
    X = design_matrix(d, levels, orders, ivs)
    X = X.loc[:, X.std() > 0]
    n, k = len(X), X.shape[1]
    if k == 0 or n < k + 10:
        return None, f"العينة الكاملة (n={n}) صغيرة على {k} من المعاملات."
    M = X.to_numpy(float)
    if np.linalg.matrix_rank(np.column_stack([np.ones(n), M])) < k + 1:
        return None, "يوجد ازدواج خطي تام بين المتغيرات المستقلة؛ احذف المتغير المكرر."
    vif = np.diag(np.linalg.inv(np.atleast_2d(np.corrcoef(M, rowvar=False))))

    if binary:
        cats = [c for c in orders[dv] if (d[dv] == c).any()]
        y = (d[dv] == cats[1]).to_numpy(float)
        beta, se = fit_logistic(M, y)
        p = 2 * stats.norm.sf(np.abs(beta / se))
        table = pd.DataFrame({
            "المتغير": X.columns, "B": beta[1:], "SE": se[1:], "Odds Ratio": np.exp(beta[1:]),
            "95% CI أدنى": np.exp(beta[1:] - 1.96 * se[1:]), "95% CI أعلى": np.exp(beta[1:] + 1.96 * se[1:]),
            "p-value": p[1:], "VIF": vif})
        events = int(min(y.sum(), n - y.sum()))
        note = f"انحدار لوجستي: احتمال «{cats[1]}» مقابل «{cats[0]}»، n={n}."
        if events / k < 10:
            note += f" ⚠️ الفئة الأقل ({events}) قليلة على {k} معاملات (يفضل 10 لكل معامل)."
    else:
        y = d[dv].to_numpy(float)
        A = np.column_stack([np.ones(n), M])
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        resid = y - A @ beta
        dfe = n - k - 1
        se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * (resid @ resid) / dfe)
        t = beta / se
        r2 = 1 - (resid @ resid) / np.sum((y - y.mean()) ** 2)
        crit = stats.t.ppf(0.975, dfe)
        table = pd.DataFrame({
            "المتغير": X.columns, "B": beta[1:], "SE": se[1:],
            "Beta المعياري": beta[1:] * M.std(0, ddof=1) / y.std(ddof=1),
            "95% CI أدنى": beta[1:] - crit * se[1:], "95% CI أعلى": beta[1:] + crit * se[1:],
            "p-value": 2 * stats.t.sf(np.abs(t[1:]), dfe), "VIF": vif})
        model_p = stats.f.sf((r2 / k) / ((1 - r2) / dfe), k, dfe)
        note = f"انحدار خطي متعدد: R² = {r2:.3f}، p للنموذج = {model_p:.4f}، n={n}."
    if vif.max() > 5:
        note += " ⚠️ VIF أكبر من 5: متغيرات مستقلة متداخلة."
    return table, note


def forest_importance(data, levels, orders, dv, ivs):
    """أهمية العوامل بـ Random Forest (Permutation على بيانات لم يتدرب عليها)."""
    d = data[[dv] + ivs].dropna()
    n = len(d)
    if n < 30:
        return None, f"يلزم 30 حالة كاملة على الأقل (المتوفر {n})."
    X = d[ivs].copy()
    for iv in ivs:
        if levels[iv] == ORDINAL:
            X[iv] = X[iv].map({c: i + 1 for i, c in enumerate(orders[iv])}).astype(float)
    nominal = [iv for iv in ivs if levels[iv] == NOMINAL]
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), nominal)], remainder="passthrough")
    classification = levels[dv] != SCALE
    if classification:
        y = d[dv].to_numpy()
        smallest = d[dv].value_counts().min()
        if d[dv].nunique() < 2 or d[dv].nunique() > 10 or smallest < 5:
            return None, "يلزم من فئتين إلى 10 فئات، وفي كل فئة 5 حالات على الأقل."
        model = RandomForestClassifier(n_estimators=150, min_samples_leaf=3, random_state=42)
        folds = StratifiedKFold(5, shuffle=True, random_state=42)
        scoring = "roc_auc" if d[dv].nunique() == 2 else "balanced_accuracy"
    else:
        y = d[dv].to_numpy(float)
        model = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=42)
        folds, scoring = KFold(5, shuffle=True, random_state=42), "r2"

    importances, scores = [], []
    for train, test in folds.split(X, y):
        pipe = Pipeline([("prep", prep), ("rf", model)]).fit(X.iloc[train], y[train])
        if scoring == "roc_auc":
            scores.append(roc_auc_score(y[test] == pipe.classes_[1], pipe.predict_proba(X.iloc[test])[:, 1]))
        imp = permutation_importance(pipe, X.iloc[test], y[test], scoring=scoring, n_repeats=10, random_state=42)
        importances.append(imp.importances_mean)
        if scoring != "roc_auc":
            scores.append(pipe.score(X.iloc[test], y[test]))
    table = (pd.DataFrame({"المتغير": ivs, "الأهمية": np.mean(importances, axis=0)})
             .sort_values("الأهمية", ascending=False).reset_index(drop=True))
    metric = {"roc_auc": "AUC", "balanced_accuracy": "الدقة", "r2": "R²"}[scoring]
    note = f"متوسط {metric} بالتحقق المتقاطع = {np.mean(scores):.3f}، n={n}."
    weak = np.mean(scores) < {"roc_auc": 0.6, "balanced_accuracy": 1 / max(d[dv].nunique(), 1) + 0.1, "r2": 0.1}[scoring]
    if weak:
        note += " ⚠️ قدرة النموذج على التنبؤ ضعيفة، فلا تعتمد هذا الترتيب."
    return table, note


# ───────────────────────── 4) الجداول الوصفية والتصدير ─────────────────────────
def descriptives(data, levels, orders, columns):
    scale_rows, freq_rows = [], []
    for col in columns:
        s = data[col].dropna()
        if s.empty:
            continue
        if levels[col] == SCALE:
            scale_rows.append({"المتغير": col, "N": len(s), "المفقود": int(data[col].isna().sum()),
                               "المتوسط": s.mean(), "الانحراف المعياري": s.std(), "الوسيط": s.median(),
                               "أدنى": s.min(), "أعلى": s.max()})
        else:
            counts = s.value_counts()
            cumulative = 0.0
            for cat in orders[col]:
                c = int(counts.get(cat, 0))
                if c:
                    cumulative += 100 * c / len(s)
                    freq_rows.append({"المتغير": col, "الفئة": cat, "التكرار": c,
                                      "النسبة %": round(100 * c / len(s), 1),
                                      "النسبة التراكمية %": round(cumulative, 1)})
    return pd.DataFrame(scale_rows), pd.DataFrame(freq_rows)


def to_excel(sheets):
    """ملف Excel من اليمين لليسار، مع منع تنفيذ النصوص كمعادلات."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, table in sheets.items():
            if table is None or table.empty:
                continue
            table.to_excel(writer, sheet_name=name[:31], index=False)
            ws = writer.sheets[name[:31]]
            ws.sheet_view.rightToLeft = True
            for row in ws.iter_rows():
                for cell in row:
                    if cell.data_type == "f":
                        cell.data_type = "s"
            for column in ws.columns:
                width = max(len(str(c.value or "")) for c in column)
                ws.column_dimensions[column[0].column_letter].width = min(max(width + 2, 10), 60)
    return buffer.getvalue()


# ───────────────────────── 5) الواجهة ─────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap');
.stApp { direction: rtl; text-align: right; }
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp li, .stApp button, .stApp input, .stApp textarea
  { font-family: 'Cairo', sans-serif; }
[data-testid="stDataFrame"], [data-testid="stDataEditor"], .js-plotly-plot { direction: ltr; }
.hero { background: linear-gradient(120deg,#0b1f4d,#4b2a8a); color:#fff; padding:22px 28px;
        border-radius:16px; border-bottom:5px solid #d4af37; margin-bottom:18px; }
.hero h1 { color:#fff; margin:0; font-size:1.8rem; } .hero p { color:#f1e6bd; margin:4px 0 0; }
.verdict { padding:18px 24px; border-radius:14px; font-size:1.25rem; font-weight:700; margin:8px 0 16px; }
.yes { background:#0b1f4d; color:#fff; border-right:10px solid #d4af37; }
.no  { background:#eeeaf6; color:#3b246b; border-right:10px solid #6b4bb5; }
.stTabs [aria-selected="true"] { color:#7b55c7; font-weight:700; }
</style>
"""


def show(df, **kwargs):
    st.dataframe(df, width="stretch", hide_index=True, **kwargs)


def bar_chart(table, x, y, title, color=None):
    fig = px.bar(table, x=x, y=y, orientation="h", title=title, color=color,
                 color_discrete_map={"نعم": "#d4af37", "لا": "#8d86a8"})
    if color is None:
        fig.update_traces(marker_color="#6b4bb5")
    fig.update_yaxes(categoryorder="array", categoryarray=list(table[y])[::-1], title="", automargin=True)
    fig.update_layout(height=max(320, 45 * len(table) + 120))
    st.plotly_chart(fig)


def render_results(res):
    table = res["results"]
    for msg in res["messages"]:
        st.warning(msg)
    if table.empty:
        st.error("لم ينجح أي اختبار. راجع تصنيف المتغيرات.")
        return
    significant = table[table["دال؟"] == "نعم"]
    if len(significant):
        survive = int((table["p (Holm)"] < ALPHA).sum())
        st.markdown(f'<div class="verdict yes">✅ توجد دلالة إحصائية / نتيجة بحثية: {len(significant)} من '
                    f'{len(table)} متغير (p &lt; 0.05)</div>', unsafe_allow_html=True)
        st.caption(f"بعد تصحيح Holm للمقارنات المتعددة يبقى دالاً: {survive}.")
    else:
        st.markdown('<div class="verdict no">لا توجد فروق أو علاقة ذات دلالة إحصائية (p ≥ 0.05)</div>',
                    unsafe_allow_html=True)
    if not res["design"].startswith("Experimental"):
        st.info("تصميم الدراسة قائم على الملاحظة: النتائج تعني ارتباطاً ولا تثبت سببية.")

    st.subheader("🏆 ترتيب العوامل المؤثرة")
    show(table[["الترتيب", "المتغير المستقل", "p-value", "دال؟", "حجم الأثر", "مقياس الأثر", "قوة الأثر"]])
    bar_chart(table, "الأثر الموحد", "المتغير المستقل", "قوة الأثر (مقياس تقريبي موحد من 0 إلى 1)", color="دال؟")

    st.subheader("📋 المخرجات الإحصائية التفصيلية")
    show(table.drop(columns=["الأثر الموحد"]))
    for _, row in table.iterrows():
        st.markdown(f"- {html.escape(str(row['التفسير']))}")
    if not res["posthoc"].empty:
        st.markdown("**المقارنات البعدية (Post-hoc)**")
        show(res["posthoc"])

    st.subheader("🧮 التحليل متعدد المتغيرات")
    st.caption(res["model_note"])
    if res["model"] is not None:
        show(res["model"])
    st.caption(res["forest_note"])
    if res["forest"] is not None:
        bar_chart(res["forest"], "الأهمية", "المتغير", "أهمية العوامل (Random Forest)")

    st.subheader("📊 الإحصاء الوصفي")
    if not res["scale"].empty:
        show(res["scale"])
    if not res["freq"].empty:
        show(res["freq"])

    st.download_button("⬇️ تنزيل كل النتائج (Excel)", res["excel"], "statistical_results.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")


def main():
    st.set_page_config(page_title="ANALYSIS AI", page_icon="📊", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>📊 ANALYSIS AI</h1>'
                '<p>حلّل بيانات بحثك بالعربية: ارفع الملف، راجع التصنيف، واحصل على النتائج</p></div>',
                unsafe_allow_html=True)

    upload = st.file_uploader("ارفع ملف البيانات (xlsx أو csv): الصف الأول أسماء المتغيرات", type=["xlsx", "csv"])
    if upload is None:
        st.info("ابدأ برفع الملف. كل صف يمثل مشاركاً واحداً، وكل عمود يمثل متغيراً.")
        return
    content = upload.getvalue()
    try:
        sheet = None
        if upload.name.lower().endswith(".xlsx"):
            sheets = pd.ExcelFile(io.BytesIO(content)).sheet_names
            sheet = st.selectbox("ورقة العمل", sheets) if len(sheets) > 1 else sheets[0]
        file_id = hashlib.md5(content + str(sheet).encode()).hexdigest()
        if st.session_state.get("file_id") != file_id:
            df = read_file(upload.name, content, sheet)
            st.session_state.update(file_id=file_id, df=df, meta=classify(df), output=None)
    except Exception as exc:
        st.error(f"تعذر قراءة الملف: {exc}")
        return
    df, meta = st.session_state.df, st.session_state.meta
    if df.empty or df.shape[1] < 2:
        st.error("الملف يجب أن يحتوي على عمودين وصف بيانات على الأقل.")
        return

    # نموذج بيانات الدراسة
    with st.container(border=True):
        st.subheader("📝 بيانات الدراسة")
        a, b = st.columns(2)
        title = a.text_input("عنوان البحث")
        design = b.selectbox("نوع الدراسة", DESIGNS)
        population = st.text_input("الفئة المستهدفة / وصف العينة")
        dv = st.selectbox("المتغير التابع (النتيجة)", list(df.columns), index=None,
                          placeholder="اختر المتغير", key=f"dv{file_id}")
        ivs = st.multiselect("المتغيرات المستقلة", [c for c in df.columns if c != dv],
                             placeholder="اختر متغيراً أو أكثر", key=f"iv{file_id}")
        fill = st.checkbox("تعويض القيم المفقودة في المتغيرات المستقلة (وسيط / منوال)",
                           help="غير مفعل افتراضياً: تُستبعد الحالة الناقصة من الاختبار الذي يحتاجها فقط. "
                                "إذا فعلته فاذكر ذلك في منهجية البحث.")
        run = st.button("🚀 ابدأ التحليل", type="primary")

    tab_data, tab_vars, tab_res = st.tabs(["📄 عرض البيانات", "🔤 عرض المتغيرات", "📈 النتائج"])
    with tab_data:
        x, y, z = st.columns(3)
        x.metric("حجم العينة N", len(df))
        y.metric("عدد المتغيرات", df.shape[1])
        z.metric("القيم المفقودة", int(df.isna().sum().sum()))
        st.dataframe(df, width="stretch")
    with tab_vars:
        st.caption("راجع «مستوى القياس» قبل التحليل لأنه يحدد الاختبار. يمكنك التعديل مباشرة في الجدول.")
        edited = st.data_editor(
            meta, key=f"meta{file_id}", width="stretch", hide_index=True,
            disabled=["المتغير", "نوع البيانات", "عدد القيم المختلفة", "القيم المفقودة", "ملاحظة"],
            column_config={"مستوى القياس": st.column_config.SelectboxColumn(options=LEVELS, required=True),
                           "ترتيب الفئات": st.column_config.TextColumn(help="من الأدنى للأعلى، تفصلها فاصلة")})

    # بصمة الإعدادات: أي تغيير يلغي النتائج القديمة
    signature = str((design, title, population, dv, ivs, fill, edited.to_dict("records")))
    if run:
        if not dv or not ivs:
            st.error("اختر المتغير التابع ومتغيراً مستقلاً واحداً على الأقل.")
        else:
            with st.spinner("جارٍ التحليل..."):
                st.session_state.output = analyze_all(df, edited, dv, ivs, fill,
                                                      title, design, population)
                st.session_state.signature = signature
            st.success("اكتمل التحليل. افتح تبويب «النتائج».")

    with tab_res:
        output = st.session_state.get("output")
        if output is None or st.session_state.get("signature") != signature:
            st.info("اضبط المتغيرات ثم اضغط «ابدأ التحليل».")
        else:
            render_results(output)


def analyze_all(df, meta, dv, ivs, fill, title, design, population):
    """خط التحليل الكامل، مستقل عن الواجهة."""
    data, levels, orders, messages = prepare(df, meta)
    bad = [c for c in [dv] + ivs if data[c].nunique() < 2 or
           "لا يصلح" in str(meta.set_index("المتغير").loc[c, "ملاحظة"]) and levels[c] == NOMINAL]
    if dv in bad:
        messages.append(f"المتغير التابع «{dv}» ثابت أو معرّف ولا يصلح للتحليل.")
        ivs_ok = []
    else:
        ivs_ok = [c for c in ivs if c not in bad]
        messages += [f"استُبعد «{c}»: ثابت أو معرّف." for c in bad]
    if fill:
        data, log = impute(data, levels, ivs_ok)
        messages += log
    results, posthoc, errors = run_analysis(data, levels, orders, dv, ivs_ok)
    messages += errors

    model = forest = None
    model_note = forest_note = "لم يُنفذ النموذج."
    if ivs_ok:
        try:
            model, model_note = regression_model(data, levels, orders, dv, ivs_ok)
        except Exception as exc:
            model_note = f"تعذر الانحدار: {exc}"
        if len(ivs_ok) > 1:
            try:
                forest, forest_note = forest_importance(data, levels, orders, dv, ivs_ok)
            except Exception as exc:
                forest_note = f"تعذر حساب الأهمية: {exc}"
        else:
            forest_note = "ترتيب الأهمية يحتاج متغيرين مستقلين على الأقل."
    scale, freq = descriptives(data, levels, orders, [c for c in [dv] + ivs if c not in bad])

    info = pd.DataFrame({"البند": ["عنوان البحث", "نوع الدراسة", "الفئة المستهدفة", "المتغير التابع",
                                   "حجم العينة", "مستوى الدلالة", "ملاحظة الانحدار", "ملاحظة الأهمية"],
                         "القيمة": [title, design, population, dv, len(df), ALPHA, model_note, forest_note]})
    excel = to_excel({"معلومات الدراسة": info, "النتائج": results.drop(columns=["الأثر الموحد"], errors="ignore"),
                      "المقارنات البعدية": posthoc, "الانحدار": model, "أهمية العوامل": forest,
                      "وصفي كمي": scale, "التكرارات": freq,
                      "تنبيهات": pd.DataFrame({"تنبيه": messages}), "المتغيرات": meta})
    return dict(results=results, posthoc=posthoc, messages=messages, model=model, model_note=model_note,
                forest=forest, forest_note=forest_note, scale=scale, freq=freq, excel=excel, design=design)


if __name__ == "__main__":
    main()
