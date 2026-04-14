import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import geopandas as gpd
import plotly.express as px
import statsmodels.api as sm
import streamlit as st

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title='Proiect analiza organizatii', layout='wide')

STARBUCKS_PATH = 'Starbucks_StoreLocations.csv'
MCD_PATH = 'McDonald_s_Reviews.csv'


@st.cache_data
def load_data():
    sb = pd.read_csv(STARBUCKS_PATH, encoding='latin1')
    mc = pd.read_csv(MCD_PATH, encoding='latin1')
    return sb, mc


def clean_starbucks(df: pd.DataFrame):
    data = df.copy()
    data.columns = [c.strip().lower().replace(' ', '_').replace('/', '_') for c in data.columns]

    for col in ['latitude', 'longitude']:
        data[col] = pd.to_numeric(data[col], errors='coerce')

    text_cols = ['city', 'state_province', 'country', 'ownership_type', 'timezone', 'store_name']
    for col in text_cols:
        data[col] = data[col].astype(str).str.strip()
        data[col] = data[col].replace({'nan': np.nan, 'None': np.nan, '': np.nan})

    data['has_phone'] = data['phone_number'].notna().astype(int)
    data['has_postcode'] = data['postcode'].notna().astype(int)
    data['country'] = data['country'].fillna('Unknown')
    data['city'] = data['city'].fillna('Unknown')
    data['state_province'] = data['state_province'].fillna('Unknown')
    data['ownership_type'] = data['ownership_type'].fillna('Unknown')
    data['timezone'] = data['timezone'].fillna('Unknown')

    median_lat = data['latitude'].median()
    median_lon = data['longitude'].median()
    data['latitude'] = data['latitude'].fillna(median_lat)
    data['longitude'] = data['longitude'].fillna(median_lon)

    # outlier handling using IQR clipping
    for col in ['latitude', 'longitude']:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        data[f'{col}_outlier'] = ((data[col] < lower) | (data[col] > upper)).astype(int)
        data[col] = data[col].clip(lower=lower, upper=upper)

    data['ownership_binary'] = np.where(data['ownership_type'].eq('Licensed'), 1, 0)
    data['store_name_length'] = data['store_name'].astype(str).str.len()

    gdf = gpd.GeoDataFrame(
        data,
        geometry=gpd.points_from_xy(data['longitude'], data['latitude']),
        crs='EPSG:4326'
    )
    return data, gdf


def parse_review_time(value: str) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).lower().strip()
    if 'day' in text:
        num = 1 if text.startswith('a ') else int(text.split()[0])
        return num / 30.0
    if 'week' in text:
        num = 1 if text.startswith('a ') else int(text.split()[0])
        return num * 7 / 30.0
    if 'month' in text:
        num = 1 if text.startswith('a ') else int(text.split()[0])
        return float(num)
    if 'year' in text:
        num = 1 if text.startswith('a ') else int(text.split()[0])
        return float(num * 12)
    return np.nan


def clean_mcd(df: pd.DataFrame):
    data = df.copy()
    data.columns = [c.strip().lower().replace(' ', '_').replace('/', '_') for c in data.columns]

    data['rating_num'] = data['rating'].astype(str).str.extract(r'(\d)').astype(float)
    data['rating_count_num'] = (
        data['rating_count'].astype(str)
        .str.replace(',', '', regex=False)
        .str.extract(r'(\d+)')
        .astype(float)
    )
    data['review_length'] = data['review'].astype(str).str.len()
    data['months_since_review'] = data['review_time'].apply(parse_review_time)
    data['is_positive'] = (data['rating_num'] >= 4).astype(int)

    data['latitude'] = pd.to_numeric(data['latitude'], errors='coerce')
    data['longitude'] = pd.to_numeric(data['longitude'], errors='coerce')

    # extract state and city from address
    data['state'] = data['store_address'].astype(str).str.extract(r',\s*([A-Z]{2})\s+\d{5}')
    data['city'] = data['store_address'].astype(str).str.extract(r'^[^,]+,\s*([^,]+),')
    data['state'] = data['state'].fillna('Unknown')
    data['city'] = data['city'].fillna('Unknown')

    for col in ['latitude', 'longitude', 'rating_count_num', 'review_length', 'months_since_review']:
        data[col] = data[col].fillna(data[col].median())

    for col in ['rating_count_num', 'review_length', 'months_since_review']:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        data[f'{col}_outlier'] = ((data[col] < lower) | (data[col] > upper)).astype(int)
        data[col] = data[col].clip(lower=lower, upper=upper)

    gdf = gpd.GeoDataFrame(
        data,
        geometry=gpd.points_from_xy(data['longitude'], data['latitude']),
        crs='EPSG:4326'
    )
    return data, gdf


def show_dataset_overview(df: pd.DataFrame, name: str):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Rows', f'{len(df):,}')
    c2.metric('Columns', df.shape[1])
    c3.metric('Missing values', int(df.isna().sum().sum()))
    c4.metric('Duplicate rows', int(df.duplicated().sum()))
    st.dataframe(df.head(10), use_container_width=True)


def starbucks_country_summary(data: pd.DataFrame):
    summary = data.groupby('country').agg(
        stores=('store_number', 'count'),
        cities=('city', 'nunique'),
        avg_latitude=('latitude', 'mean'),
        avg_longitude=('longitude', 'mean'),
        licensed_share=('ownership_binary', 'mean'),
        phone_share=('has_phone', 'mean'),
        postcode_share=('has_postcode', 'mean'),
        ownership_types=('ownership_type', 'nunique')
    ).reset_index()
    summary['stores_per_city'] = summary['stores'] / summary['cities'].replace(0, 1)
    summary['size_group'] = pd.qcut(summary['stores'].rank(method='first'), q=3, labels=['Low', 'Medium', 'High'])
    summary['expansion_score'] = (
        0.40 * (1 - minmax(summary['stores'])) +
        0.20 * minmax(summary['cities']) +
        0.20 * (1 - summary['licensed_share']) +
        0.20 * minmax(summary['ownership_types'])
    )
    return summary.sort_values('stores', ascending=False)


def mcd_store_summary(data: pd.DataFrame):
    summary = data.groupby(['store_address', 'state', 'city']).agg(
        reviews=('reviewer_id', 'count'),
        avg_rating=('rating_num', 'mean'),
        avg_review_length=('review_length', 'mean'),
        rating_count=('rating_count_num', 'max'),
        latitude=('latitude', 'mean'),
        longitude=('longitude', 'mean'),
        recency=('months_since_review', 'mean'),
        positive_share=('is_positive', 'mean')
    ).reset_index()
    summary['engagement_gap'] = summary['rating_count'] - summary['reviews']
    summary['opportunity_score'] = (
        0.45 * (1 - minmax(summary['avg_rating'])) +
        0.25 * minmax(summary['reviews']) +
        0.20 * minmax(summary['engagement_gap']) +
        0.10 * (1 - minmax(summary['positive_share']))
    )
    return summary.sort_values('avg_rating', ascending=False)


def minmax(series: pd.Series) -> pd.Series:
    s = series.astype(float)
    denom = s.max() - s.min()
    if denom == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.min()) / denom


def run_starbucks_logistic(data: pd.DataFrame):
    features = ['country', 'city', 'timezone', 'latitude', 'longitude', 'has_phone', 'has_postcode', 'store_name_length']
    X = data[features]
    y = data['ownership_binary']

    cat_cols = ['country', 'city', 'timezone']
    num_cols = ['latitude', 'longitude', 'has_phone', 'has_postcode', 'store_name_length']

    preprocessor = ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ]), cat_cols)
    ])

    model = Pipeline([
        ('prep', preprocessor),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)
    return acc, cm, pd.DataFrame(report).transpose().round(3)


def run_starbucks_clustering(summary: pd.DataFrame):
    features = summary[['stores', 'cities', 'licensed_share', 'stores_per_city']].copy()
    scaled = StandardScaler().fit_transform(features)
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = km.fit_predict(scaled)
    out = summary.copy()
    out['cluster'] = labels
    return out


def run_starbucks_regression(summary: pd.DataFrame):
    model_df = summary[['stores', 'cities', 'licensed_share', 'phone_share', 'postcode_share', 'ownership_types']].copy()
    X = model_df[['cities', 'licensed_share', 'phone_share', 'postcode_share', 'ownership_types']]
    X = sm.add_constant(X)
    y = model_df['stores']
    model = sm.OLS(y, X).fit()
    pred = model.predict(X)
    metrics = {
        'R2': r2_score(y, pred),
        'RMSE': np.sqrt(mean_squared_error(y, pred))
    }
    return model, metrics


def run_mcd_logistic(data: pd.DataFrame):
    features = ['state', 'city', 'rating_count_num', 'review_length', 'months_since_review', 'latitude', 'longitude']
    X = data[features]
    y = data['is_positive']

    cat_cols = ['state', 'city']
    num_cols = ['rating_count_num', 'review_length', 'months_since_review', 'latitude', 'longitude']

    preprocessor = ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ]), cat_cols)
    ])

    model = Pipeline([
        ('prep', preprocessor),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)
    return acc, cm, pd.DataFrame(report).transpose().round(3)


def run_mcd_clustering(summary: pd.DataFrame):
    features = summary[['avg_rating', 'reviews', 'rating_count', 'positive_share']].copy()
    scaled = StandardScaler().fit_transform(features)
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = km.fit_predict(scaled)
    out = summary.copy()
    out['cluster'] = labels
    return out


def run_mcd_regression(summary: pd.DataFrame):
    model_df = summary[['avg_rating', 'reviews', 'avg_review_length', 'rating_count', 'recency', 'positive_share']].copy()
    X = model_df[['reviews', 'avg_review_length', 'rating_count', 'recency', 'positive_share']]
    X = sm.add_constant(X)
    y = model_df['avg_rating']
    model = sm.OLS(y, X).fit()
    pred = model.predict(X)
    metrics = {
        'R2': r2_score(y, pred),
        'RMSE': np.sqrt(mean_squared_error(y, pred))
    }
    return model, metrics


def plot_missing_values(df: pd.DataFrame, title: str):
    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    if missing.empty:
        st.success('No missing values detected after loading.')
        return
    fig = px.bar(missing.reset_index(), x='index', y=0, title=title, labels={'index': 'Column', '0': 'Missing values'})
    st.plotly_chart(fig, use_container_width=True)


def plot_geo_points(gdf: gpd.GeoDataFrame, color_col: str, title: str, hover_col: str):
    sample = gdf.dropna(subset=['latitude', 'longitude']).sample(min(3000, len(gdf.dropna(subset=['latitude', 'longitude']))), random_state=42)
    fig = px.scatter_geo(
        sample,
        lat='latitude',
        lon='longitude',
        color=color_col,
        hover_name=hover_col,
        title=title,
        opacity=0.6
    )
    fig.update_layout(height=500, margin=dict(l=0, r=0, t=50, b=0))
    st.plotly_chart(fig, use_container_width=True)


def make_boxplot(df: pd.DataFrame, col: str, title: str):
    fig = px.box(df, y=col, title=title)
    st.plotly_chart(fig, use_container_width=True)


def home_page(sb_raw, mc_raw, sb_clean, mc_clean):
    st.title('Business Analysis Project - Starbucks and McDonald\'s')
    st.write('Simple Streamlit application for business analysis, data cleaning, modeling, and expansion insights.')

    st.subheader('Project objectives')
    st.markdown(
        '''
        - analyze two different datasets;
        - clean missing values and outliers;
        - apply encoding and scaling;
        - compute descriptive statistics, grouping, and aggregation in pandas;
        - use group functions and comparative indicators;
        - apply scikit-learn methods: clustering and logistic regression;
        - apply statsmodels multiple regression;
        - use geopandas for spatial data handling;
        - build a simple Streamlit interface.
        '''
    )

    st.subheader('Requirement checklist')
    checklist = pd.DataFrame({
        'Requirement': [
            'Streamlit display and charts',
            'GeoPandas usage',
            'Missing value treatment',
            'Outlier treatment',
            'Data encoding',
            'Scaling',
            'Pandas statistics / grouping / aggregation',
            'Group functions',
            'scikit-learn clustering',
            'scikit-learn logistic regression',
            'statsmodels multiple regression'
        ],
        'Included': ['Yes'] * 11
    })
    st.dataframe(checklist, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader('Starbucks raw data')
        show_dataset_overview(sb_raw, 'Starbucks')
    with c2:
        st.subheader('McDonald\'s raw data')
        show_dataset_overview(mc_raw, 'McDonald')

    st.subheader('Data after cleaning')
    c3, c4 = st.columns(2)
    c3.metric('Starbucks cleaned rows', f'{len(sb_clean):,}')
    c4.metric('McDonald cleaned rows', f'{len(mc_clean):,}')


def starbucks_page(sb_raw, sb_clean, sb_gdf):
    st.title('Starbucks - analiza setului de date')

    tab1, tab2, tab3, tab4 = st.tabs([
        'Analiza 1 - curatare date',
        'Analiza 2 - statistici si agregari',
        'Analiza 3 - analiza geografica',
        'Analiza 4 - modele si interpretare'
    ])

    with tab1:
        st.subheader('Analiza 1. Curatarea datelor: valori lipsa, valori extreme, variabile noi')
        c1, c2 = st.columns(2)
        with c1:
            plot_missing_values(sb_raw, 'Valori lipsa in datele brute Starbucks')
        with c2:
            st.write('Numar valori extreme identificate prin metoda IQR')
            outlier_counts = sb_clean[['latitude_outlier', 'longitude_outlier']].sum().reset_index()
            outlier_counts.columns = ['variabila', 'numar']
            fig = px.bar(outlier_counts, x='variabila', y='numar', title='Valori extreme detectate')
            st.plotly_chart(fig, use_container_width=True)

        st.write('Esantion dupa curatare')
        st.dataframe(sb_clean.head(20), use_container_width=True)

    with tab2:
        st.subheader('Analiza 2. Statistici descriptive, grupare, agregare si functii de grup')
        country_summary = starbucks_country_summary(sb_clean)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(country_summary.head(15), x='country', y='stores', title='Top 15 tari dupa numarul de locatii Starbucks')
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.scatter(country_summary, x='cities', y='stores', size='stores', color='size_group', hover_name='country',
                             title='Relatia dintre numarul de orase si numarul de locatii')
            st.plotly_chart(fig, use_container_width=True)

        st.write('Tabel agregat la nivel de tara')
        st.dataframe(country_summary.head(25), use_container_width=True)

        st.write('Exemplu functie de grup: ponderea locatiei in totalul tarii')
        sb_clean['country_store_share'] = sb_clean.groupby('country')['store_number'].transform('count') / len(sb_clean)
        st.dataframe(sb_clean[['country', 'store_number', 'country_store_share']].head(20), use_container_width=True)

    with tab3:
        st.subheader('Analiza 3. Reprezentare geografica folosind GeoPandas')
        st.write('Setul de date a fost transformat in GeoDataFrame pentru analiza spatiala.')
        st.write(f'Sistem de coordonate: {sb_gdf.crs}')
        bounds = pd.DataFrame([sb_gdf.total_bounds], columns=['min_longitude', 'min_latitude', 'max_longitude', 'max_latitude'])
        st.dataframe(bounds, use_container_width=True, hide_index=True)
        plot_geo_points(sb_gdf, 'ownership_type', 'Distributia globala a locatiilor Starbucks', 'store_name')

    with tab4:
        st.subheader('Analiza 4. Codificare, scalare, regresie logistica, clusterizare, regresie multipla')

        acc, cm, report = run_starbucks_logistic(sb_clean)
        st.write(f'Acuratete regresie logistica pentru clasificarea Licensed vs Non-Licensed: **{acc:.3f}**')
        c1, c2 = st.columns(2)
        with c1:
            st.write('Raport de clasificare')
            st.dataframe(report, use_container_width=True)
        with c2:
            st.write('Matrice de confuzie')
            st.dataframe(pd.DataFrame(cm, index=['Real 0', 'Real 1'], columns=['Predictie 0', 'Predictie 1']), use_container_width=True)

        country_summary = starbucks_country_summary(sb_clean)
        clustered = run_starbucks_clustering(country_summary)
        fig = px.scatter(clustered, x='cities', y='stores', color=clustered['cluster'].astype(str), hover_name='country',
                         title='Clusterizarea tarilor in functie de amprenta comerciala')
        st.plotly_chart(fig, use_container_width=True)

        model, metrics = run_starbucks_regression(country_summary)
        st.write(f"Regresie multipla cu statsmodels -> R2: **{metrics['R2']:.3f}**, RMSE: **{metrics['RMSE']:.2f}**")
        st.text(model.summary().as_text())

def mcd_page(mc_raw, mc_clean, mc_gdf):
    st.title("McDonald's - analiza setului de date")

    tab1, tab2, tab3, tab4 = st.tabs([
        'Analiza 1 - curatare date',
        'Analiza 2 - statistici si agregari',
        'Analiza 3 - analiza geografica',
        'Analiza 4 - modele si interpretare'
    ])

    with tab1:
        st.subheader('Analiza 1. Curatarea datelor: valori lipsa, valori extreme, variabile noi')
        c1, c2 = st.columns(2)
        with c1:
            plot_missing_values(mc_raw, "Valori lipsa in datele brute McDonald's")
        with c2:
            outlier_cols = ['rating_count_num_outlier', 'review_length_outlier', 'months_since_review_outlier']
            outlier_counts = mc_clean[outlier_cols].sum().reset_index()
            outlier_counts.columns = ['variabila', 'numar']
            fig = px.bar(outlier_counts, x='variabila', y='numar', title='Valori extreme detectate')
            st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            make_boxplot(mc_clean, 'rating_count_num', 'Distribuirea rating_count dupa tratarea valorilor extreme')
        with c4:
            make_boxplot(mc_clean, 'review_length', 'Distribuirea lungimii review-urilor dupa tratarea valorilor extreme')

        st.dataframe(mc_clean.head(20), use_container_width=True)

    with tab2:
        st.subheader('Analiza 2. Statistici descriptive, grupare, agregare si functii de grup')
        store_summary = mcd_store_summary(mc_clean)
        state_summary = mc_clean.groupby('state').agg(
            reviews=('reviewer_id', 'count'),
            avg_rating=('rating_num', 'mean'),
            avg_length=('review_length', 'mean'),
            positive_share=('is_positive', 'mean')
        ).reset_index().sort_values('reviews', ascending=False)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(state_summary.head(10), x='state', y='reviews', title='Top state dupa volumul de review-uri')
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.bar(state_summary.head(10), x='state', y='avg_rating', title='Rating mediu pe state')
            st.plotly_chart(fig, use_container_width=True)

        st.write('Tabel agregat la nivel de locatie')
        st.dataframe(store_summary.sort_values('reviews', ascending=False).head(20), use_container_width=True)

        st.write('Exemplu functie de grup: abaterea rating-ului fata de media statului')
        mc_clean['state_avg_rating'] = mc_clean.groupby('state')['rating_num'].transform('mean')
        mc_clean['rating_minus_state_avg'] = mc_clean['rating_num'] - mc_clean['state_avg_rating']
        st.dataframe(mc_clean[['state', 'rating_num', 'state_avg_rating', 'rating_minus_state_avg']].head(20), use_container_width=True)

    with tab3:
        st.subheader('Analiza 3. Reprezentare geografica folosind GeoPandas')
        st.write(f'Sistem de coordonate: {mc_gdf.crs}')
        bounds = pd.DataFrame([mc_gdf.total_bounds], columns=['min_longitude', 'min_latitude', 'max_longitude', 'max_latitude'])
        st.dataframe(bounds, use_container_width=True, hide_index=True)
        plot_geo_points(mc_gdf, "state", "Distributia geografica a review-urilor McDonald\'s", "store_address")

    with tab4:
        st.subheader('Analiza 4. Codificare, scalare, regresie logistica, clusterizare, regresie multipla')
        acc, cm, report = run_mcd_logistic(mc_clean)
        st.write(f'Acuratete regresie logistica pentru clasificarea review-urilor pozitive vs negative: **{acc:.3f}**')
        c1, c2 = st.columns(2)
        with c1:
            st.dataframe(report, use_container_width=True)
        with c2:
            st.dataframe(pd.DataFrame(cm, index=['Real 0', 'Real 1'], columns=['Predictie 0', 'Predictie 1']), use_container_width=True)

        store_summary = mcd_store_summary(mc_clean)
        clustered = run_mcd_clustering(store_summary)
        fig = px.scatter(clustered, x='reviews', y='avg_rating', color=clustered['cluster'].astype(str),
                         size='rating_count', hover_name='store_address', title='Clusterizarea locatiilor dupa performanta si engagement')
        st.plotly_chart(fig, use_container_width=True)

        model, metrics = run_mcd_regression(store_summary)
        st.write(f"Regresie multipla cu statsmodels -> R2: **{metrics['R2']:.3f}**, RMSE: **{metrics['RMSE']:.3f}**")
        st.text(model.summary().as_text())

def main():
    sb_raw, mc_raw = load_data()
    sb_clean, sb_gdf = clean_starbucks(sb_raw)
    mc_clean, mc_gdf = clean_mcd(mc_raw)

    st.sidebar.title('Meniu')
    page = st.sidebar.radio('Alege setul de date', ['Starbucks', 'McDonalds'])

    st.sidebar.markdown('---')
    st.sidebar.write('Seturi de date utilizate:')
    st.sidebar.write('- Starbucks_StoreLocations.csv')
    st.sidebar.write('- McDonald_s_Reviews.csv')

    if page == 'Starbucks':
        starbucks_page(sb_raw, sb_clean, sb_gdf)
    else:
        mcd_page(mc_raw, mc_clean, mc_gdf)


if __name__ == '__main__':
    main()
