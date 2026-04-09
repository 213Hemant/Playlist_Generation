import joblib
import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Music Playlist Generator",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ LOAD DATA ------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed_songs.csv")
    return df

# @st.cache_resource
def load_model():
    try:
        model_data = joblib.load("music_recommendation_model.pkl")
        print("LOADED MODEL KEYS:", model_data.keys())
        return model_data
    except Exception as e:
        st.error(f"Could not load model file: {e}")
        return None

df = load_data()
model_data = load_model()

# ------------------ SIDEBAR NAV ------------------
st.sidebar.title("🎵 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Home", "Explore Data", "Processing", "Generate Playlist"]
)

# ------------------ COMMON STATS ------------------
total_tracks = df.shape[0]
total_features = df.shape[1]
clusters = df['cluster'].nunique() if 'cluster' in df.columns else "N/A"
outliers = df[df['is_outlier'] == -1].shape[0] if 'is_outlier' in df.columns else "N/A"

# ------------------ HOME PAGE ------------------
if page == "Home":

    st.title("🎧 Playlist Generation using Audio Feature Clustering")

    st.markdown("### Overview")
    st.write(
        "This project analyzes audio features of songs and uses clustering techniques "
        "to generate personalized playlists. It also demonstrates data preprocessing, "
        "visualization, and model evaluation techniques."
    )

    # ---- STATS ----
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Tracks", total_tracks)
    col2.metric("Total Features", total_features)
    col3.metric("Clusters", clusters)
    col4.metric("Outliers Detected", outliers)

    st.markdown("---")

    # ---- SAMPLE DATA ----
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.markdown("---")

    # ---- WORKFLOW ----
    st.subheader("⚙️ How It Works")
    st.markdown("""
    - Data Cleaning and Preprocessing
    - Feature Scaling
    - Clustering using K-Means
    - Outlier Detection using Isolation Forest
    - Playlist Generation based on Audio Similarity
    """)

# ------------------ PLACEHOLDERS ------------------
elif page == "Explore Data":

    import plotly.express as px
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score

    st.title("📈 Data Exploration & Visualization")

    st.markdown("### Interactive Visualization")

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    # ----------- CONTROLS -----------
    col1, col2, col3 = st.columns(3)

    x_axis = col1.selectbox("Select X-axis", numeric_cols)
    y_axis = col2.selectbox("Select Y-axis", numeric_cols)
    chart_type = col3.selectbox(
        "Chart Type",
        ["Scatter", "Histogram", "Box", "Bar"]
    )

    # ----------- FILTERS -----------
    st.markdown("### Filters")

    col4, col5, col6 = st.columns(3)

    if 'track_genre' in df.columns:
        genres = col4.multiselect(
            "Filter by Genre",
            options=sorted(df['track_genre'].unique()),
            default=None
        )
    else:
        genres = None

    if 'cluster' in df.columns:
        clusters_filter = col5.multiselect(
            "Filter by Cluster",
            options=sorted(df['cluster'].unique()),
            default=None
        )
    else:
        clusters_filter = None

    remove_outliers = col6.checkbox("Remove Outliers", value=False)

    filtered_df = df.copy()

    if genres:
        filtered_df = filtered_df[filtered_df['track_genre'].isin(genres)]

    if clusters_filter:
        filtered_df = filtered_df[filtered_df['cluster'].isin(clusters_filter)]

    if remove_outliers and 'is_outlier' in df.columns:
        filtered_df = filtered_df[filtered_df['is_outlier'] != -1]

    # ----------- CHARTS -----------
    st.markdown("### Visualization")

    if chart_type == "Scatter":
        fig = px.scatter(
            filtered_df,
            x=x_axis,
            y=y_axis,
            color='cluster' if 'cluster' in df.columns else None,
            hover_data=['track_name'] if 'track_name' in df.columns else None
        )

    elif chart_type == "Histogram":
        fig = px.histogram(filtered_df, x=x_axis)

    elif chart_type == "Box":
        fig = px.box(filtered_df, y=x_axis)

    elif chart_type == "Bar":
        fig = px.bar(
            filtered_df.groupby(x_axis)[y_axis].mean().reset_index(),
            x=x_axis,
            y=y_axis
        )

    st.plotly_chart(
        fig,
        width='stretch',
        key=f"main_chart_{chart_type}_{x_axis}_{y_axis}_{len(filtered_df)}"
    )

    st.markdown("---")

    # ----------- CORRELATION HEATMAP -----------
    st.subheader("🔗 Correlation Heatmap")

    corr = filtered_df[numeric_cols].corr()

    fig_corr = px.imshow(
        corr,
        text_auto=True,
        aspect="auto"
    )

    st.plotly_chart(
        fig_corr,
        width='stretch',
        key=f"correlation_heatmap_{len(filtered_df)}"
    )

    st.markdown("---")

    # ----------- PCA CLUSTER VISUALIZATION -----------
    if 'cluster' in df.columns:

        st.subheader("🧠 PCA Cluster Visualization")

        features = [
            'danceability', 'energy', 'loudness', 'speechiness',
            'acousticness', 'instrumentalness', 'liveness',
            'valence', 'tempo'
        ]

        available_features = [f for f in features if f in df.columns]

        if len(available_features) >= 2:

            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(filtered_df[available_features])

            pca_df = pd.DataFrame(pca_result, columns=['PC1', 'PC2'])
            pca_df['cluster'] = filtered_df['cluster'].values

            fig_pca = px.scatter(
                pca_df,
                x='PC1',
                y='PC2',
                color='cluster'
            )

            st.plotly_chart(
                fig_pca,
                width='stretch',
                key=f"pca_chart_{len(filtered_df)}"
            )

    st.markdown("---")

    # ----------- SILHOUETTE SCORE -----------
    if 'cluster' in df.columns:

        st.subheader("📏 Clustering Evaluation")

        try:
            features = [
                'danceability', 'energy', 'loudness', 'speechiness',
                'acousticness', 'instrumentalness', 'liveness',
                'valence', 'tempo'
            ]

            available_features = [f for f in features if f in df.columns]

            sample_df = filtered_df.sample(
                min(5000, len(filtered_df)),
                random_state=42
            )

            score = silhouette_score(
                sample_df[available_features],
                sample_df['cluster']
            )

            st.metric("Silhouette Score", round(score, 4))

            st.info(
                "Higher silhouette score indicates better cluster separation."
            )

        except Exception as e:
            st.warning("Could not compute silhouette score.")

elif page == "Processing":

    import plotly.express as px

    st.title("🛠️ Data Processing & Model Evaluation")

    # ------------------ BASIC INFO ------------------
    st.subheader("📊 Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Duplicate Rows", df.duplicated().sum())

    st.markdown("---")

    # ------------------ MISSING VALUES ------------------
    st.subheader("🧹 Missing Values Analysis")

    missing = df.isnull().sum().reset_index()
    missing.columns = ["Feature", "Missing Count"]

    fig_missing = px.bar(
        missing,
        x="Feature",
        y="Missing Count",
        title="Missing Values per Feature"
    )

    st.plotly_chart(fig_missing, width='stretch', key="missing_chart")

    st.markdown("---")

    # ------------------ OUTLIERS ------------------
    if 'is_outlier' in df.columns:

        st.subheader("🚨 Outlier Detection (Isolation Forest)")

        outlier_counts = df['is_outlier'].value_counts().reset_index()
        outlier_counts.columns = ["Type", "Count"]

        fig_outliers = px.pie(
            outlier_counts,
            names="Type",
            values="Count",
            title="Outlier Distribution"
        )

        st.plotly_chart(fig_outliers, width='stretch', key="outlier_chart")

        st.info("Outliers are detected using Isolation Forest.")

    st.markdown("---")

    # ------------------ CLUSTER DISTRIBUTION ------------------
    if 'cluster' in df.columns:

        st.subheader("🧠 Cluster Distribution")

        cluster_counts = df['cluster'].value_counts().reset_index()
        cluster_counts.columns = ["Cluster", "Count"]

        fig_cluster = px.bar(
            cluster_counts,
            x="Cluster",
            y="Count",
            title="Number of Songs per Cluster"
        )

        st.plotly_chart(fig_cluster, width='stretch', key="cluster_chart")

    st.markdown("---")

    # ------------------ FEATURE DISTRIBUTION ------------------
    st.subheader("📈 Feature Distribution")

    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    feature = st.selectbox("Select Feature", numeric_cols)

    fig_dist = px.histogram(df, x=feature)

    st.plotly_chart(fig_dist, width='stretch', key="feature_dist_chart")

    st.markdown("---")

    # ------------------ SCALING EXPLANATION ------------------
    st.subheader("⚙️ Feature Scaling")

    st.markdown("""
    - Audio features are scaled before clustering.
    - This ensures all features contribute equally.
    - Without scaling, features like tempo or loudness would dominate.
    """)

    st.markdown("---")

    # ------------------ SMOTE SECTION ------------------
    st.subheader("🧬 SMOTE (Synthetic Data Generation)")

    st.markdown("""
    SMOTE (Synthetic Minority Oversampling Technique) is used to handle class imbalance.

    In this project:
    - It is demonstrated for academic purposes.
    - It is NOT used in playlist generation.
    """)

    # Dummy visualization (since SMOTE is conceptual here)
    smote_demo = pd.DataFrame({
        "Class": ["Minority (Before)", "Majority (Before)", "Minority (After)", "Majority (After)"],
        "Count": [100, 1000, 900, 1000]
    })

    fig_smote = px.bar(
        smote_demo,
        x="Class",
        y="Count",
        title="SMOTE Effect (Illustration)"
    )

    st.plotly_chart(fig_smote, width='stretch', key="smote_chart")

    st.markdown("---")

    # ------------------ MODEL EVALUATION ------------------
    if 'cluster' in df.columns:

        from sklearn.metrics import silhouette_score

        st.subheader("📏 Clustering Performance")

        try:
            features = [
                'danceability', 'energy', 'loudness', 'speechiness',
                'acousticness', 'instrumentalness', 'liveness',
                'valence', 'tempo'
            ]

            available_features = [f for f in features if f in df.columns]

            sample_df = df.sample(min(5000, len(df)), random_state=42)

            score = silhouette_score(
                sample_df[available_features],
                sample_df['cluster']
            )

            st.metric("Silhouette Score", round(score, 4))

            st.info("Higher score → better defined clusters")

        except:
            st.warning("Could not compute silhouette score.")

elif page == "Generate Playlist":

    import plotly.express as px

    st.title("🎶 Playlist Generator")

    st.markdown("### 🎛️ Set Your Audio Preferences")

    # ----------- FEATURE INPUTS -----------
    col1, col2, col3 = st.columns(3)

    danceability = col1.slider("Danceability", 0.0, 1.0, 0.5)
    energy = col1.slider("Energy", 0.0, 1.0, 0.5)
    valence = col1.slider("Valence (Mood)", 0.0, 1.0, 0.5)

    acousticness = col2.slider("Acousticness", 0.0, 1.0, 0.5)
    instrumentalness = col2.slider("Instrumentalness", 0.0, 1.0, 0.0)
    liveness = col2.slider("Liveness", 0.0, 1.0, 0.2)

    speechiness = col3.slider("Speechiness", 0.0, 1.0, 0.1)
    loudness = col3.slider("Loudness", -60.0, 0.0, -10.0)
    tempo = col3.slider("Tempo", 50.0, 200.0, 120.0)

    top_n = st.slider("Number of Songs", 5, 50, 10)

    st.markdown("---")

    # ----------- GENERATE BUTTON -----------
    if st.button("🎧 Generate Playlist"):

        try:
            # ----------- INPUT VECTOR -----------
            input_features = np.array([[
                danceability, energy, loudness, speechiness,
                acousticness, instrumentalness, liveness,
                valence, tempo
            ]])

            # ----------- PREDICTION -----------
            if model_data is None:
                st.error("Model not loaded. Please check your .pkl file.")
                st.stop()

            # SMART MODEL HANDLING
            if isinstance(model_data, dict):
                kmeans = model_data["kmeans_model"]
                scaler = model_data["scaler"]

                # st.write("FULL model_data:", model_data)
                # st.write("TYPE:", type(model_data))

                # if isinstance(model_data, dict):
                #     st.write("KEYS INSIDE BLOCK:", list(model_data.keys()))
                #     st.write("VALUE OF kmeans_model:", model_data.get("kmeans_model"))

                # import os
                # st.write("Current working dir:", os.getcwd())

                if kmeans is None:
                    st.error("KMeans model not found in .pkl file.")
                    st.stop()

                if scaler is not None:
                    input_processed = scaler.transform(input_features)
                else:
                    input_processed = input_features

                predicted_cluster = kmeans.predict(input_processed)[0]

            else:
                # Assume pipeline or direct model
                predicted_cluster = model_data.predict(input_features)[0]

            st.success(f"Predicted Cluster: {predicted_cluster}")

            # ----------- FILTER DATA -----------
            result_df = df.copy()

            if 'cluster' in result_df.columns:
                result_df = result_df[result_df['cluster'] == predicted_cluster]

            if 'is_outlier' in result_df.columns:
                result_df = result_df[result_df['is_outlier'] != -1]

            # Sort by popularity if available
            if 'popularity' in result_df.columns:
                result_df = result_df.sort_values(by='popularity', ascending=False)

            recommendations = result_df.head(top_n)

            st.markdown("### 🎵 Recommended Songs")

            display_cols = [
                col for col in ['track_name', 'artists', 'track_genre', 'popularity']
                if col in recommendations.columns
            ]

            st.dataframe(recommendations[display_cols], width='stretch')
            st.markdown("---")

            # ----------- VISUALIZATION AFTER PLAYLIST -----------
            st.subheader("📊 Playlist Feature Analysis")

            input_dict = {
                "Feature": [
                    "danceability", "energy", "loudness", "speechiness",
                    "acousticness", "instrumentalness", "liveness",
                    "valence", "tempo"
                ],
                "Value": [
                    danceability, energy, loudness, speechiness,
                    acousticness, instrumentalness, liveness,
                    valence, tempo
                ]
            }

            input_df = pd.DataFrame(input_dict)

            fig_input = px.bar(
                input_df,
                x="Feature",
                y="Value",
                title="Your Input Profile"
            )

            st.plotly_chart(fig_input, width='stretch', key="input_profile_chart")

            # ----------- AVERAGE FEATURES OF RECOMMENDATIONS -----------
            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
            avg_features = recommendations[numeric_cols].mean().reset_index()
            avg_features.columns = ["Feature", "Value"]

            fig_avg = px.bar(
                avg_features,
                x="Feature",
                y="Value",
                title="Average Features of Recommended Songs"
            )

            st.plotly_chart(fig_avg, width='stretch', key="avg_feature_chart")
            st.markdown("---")

            st.info(
                "Songs are recommended based on cluster similarity and filtered to remove outliers."
            )

        except Exception as e:
            st.error(f"Error: {str(e)}")



    # # UNIVERSAL HANDLER
    # if isinstance(model_data, dict):
    #     st.write("Model Data Type:", type(model_data))
    #     st.write("Model Keys:", list(model_data.keys()))

    #     kmeans = model_data.get("kmeans_model")
    #     scaler = model_data.get("scaler")

    #     if kmeans is None:
    #         st.error("KMeans model not found in .pkl file.")
    #         st.stop()

    #     if scaler is not None:
    #         input_processed = scaler.transform(input_features)
    #     else:
    #         input_processed = input_features

    #     predicted_cluster = kmeans.predict(input_processed)[0]

    # else:
    #     # direct model or pipeline
    #     predicted_cluster = model_data.predict(input_features)[0]