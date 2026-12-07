from __future__ import annotations

from pathlib import Path
from typing import Iterable

import kagglehub
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


MIN_SNAPS_THRESHOLD = 500
CLUSTER_RANGE = range(2, 9)
RANDOM_STATE = 42


def load_competition_data() -> Path:
	# Download latest competition snapshot if needed and return local path.
	path = kagglehub.competition_download("nfl-big-data-bowl-2027")
	base = Path(path)
	if (base / "combine_results.csv").exists():
		data_dir = base
	elif (base / "nfl-big-data-bowl-2027" / "combine_results.csv").exists():
		data_dir = base / "nfl-big-data-bowl-2027"
	else:
		raise FileNotFoundError(
			"Could not locate combine_results.csv in downloaded competition path."
		)

	print(f"Competition data path: {data_dir}")
	return data_dir


def load_core_tables(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	player_play = pd.read_csv(data_dir / "player_play.csv")
	combine = pd.read_csv(data_dir / "combine_results.csv")
	games = pd.read_csv(data_dir / "games.csv")
	return player_play, combine, games


def build_team_playstyle_features(player_play: pd.DataFrame) -> pd.DataFrame:
	play_cols = [
		"game_id",
		"play_id",
		"team_abbr",
		"possession_team",
		"down",
		"yards_to_go",
		"quarter",
		"game_clock",
		"offense_formation",
		"receiver_alignment",
		"play_description",
		"in_motion_at_ball_snap",
		"pass_result",
		"pass_length",
		"yards_gained",
		"expected_points_added",
		"blitzing",
		"team_coverage_man_zone",
		"team_coverage_type",
		"coverage_assignment_at_snap",
		"lined_up_position",
		"rush_yards",
		"quick_pressure",
		"unblocked_pressure",
		"time_to_pressure",
		"time_to_qb_hurry",
		"sack",
	]
	plays = player_play[play_cols].drop_duplicates(subset=["game_id", "play_id", "team_abbr"])

	offense = plays[plays["team_abbr"] == plays["possession_team"]].copy()
	defense = plays[plays["team_abbr"] != plays["possession_team"]].copy()

	offense["is_pass"] = offense["pass_result"].notna()
	offense["is_shotgun"] = offense["offense_formation"].eq("SHOTGUN")
	offense["is_motion"] = offense["in_motion_at_ball_snap"].fillna(False).astype(bool)
	offense["is_explosive"] = offense["yards_gained"].fillna(0) >= 16
	offense["is_play_action"] = offense["play_description"].fillna("").str.contains("play action", case=False)
	offense["is_fourth_down"] = offense["down"].eq(4)
	offense["is_short_yds"] = offense["yards_to_go"].fillna(99) <= 2
	offense["is_fourth_short"] = offense["is_fourth_down"] & offense["is_short_yds"]
	offense["is_empty"] = offense["offense_formation"].fillna("").str.contains("EMPTY", case=False)
	offense["is_3x1"] = offense["receiver_alignment"].eq("3x1")

	offense["ytg_bucket"] = pd.cut(
		offense["yards_to_go"].fillna(99),
		bins=[-1, 2, 5, 10, 20, 200],
		labels=["short", "med", "long", "very_long", "extreme"],
	)
	league_pass_exp = (
		offense.groupby(["down", "ytg_bucket"], observed=True)["is_pass"]
		.mean()
		.rename("expected_pass_rate")
		.reset_index()
	)
	offense = offense.merge(league_pass_exp, on=["down", "ytg_bucket"], how="left")
	offense["expected_pass_rate"] = offense["expected_pass_rate"].fillna(offense["is_pass"].mean())
	offense["pass_over_expected"] = offense["is_pass"].astype(float) - offense["expected_pass_rate"]

	clock_parts = offense["game_clock"].fillna("00:00").str.split(":", expand=True)
	offense["clock_seconds"] = pd.to_numeric(clock_parts[0], errors="coerce").fillna(0) * 60 + pd.to_numeric(clock_parts[1], errors="coerce").fillna(0)
	offense["game_elapsed_seconds"] = (offense["quarter"].fillna(1) - 1) * 900 + (900 - offense["clock_seconds"])
	offense = offense.sort_values(["team_abbr", "game_id", "game_elapsed_seconds", "play_id"])
	offense["seconds_between_plays"] = offense.groupby(["team_abbr", "game_id"])["game_elapsed_seconds"].diff()
	offense["seconds_between_plays"] = offense["seconds_between_plays"].where(offense["seconds_between_plays"] > 0)

	defense["is_blitz"] = defense["blitzing"].fillna(False).astype(bool)
	defense["is_man"] = defense["team_coverage_man_zone"].eq("MAN_COVERAGE")
	defense["is_single_high"] = defense["team_coverage_type"].isin(["COVER_1_MAN", "COVER_3_ZONE"])
	defense["is_two_high"] = defense["team_coverage_type"].isin(["COVER_2_ZONE", "COVER_2_MAN", "COVER_4_ZONE", "COVER_6_ZONE"])

	defense_players = player_play[[
		"game_id",
		"play_id",
		"team_abbr",
		"possession_team",
		"coverage_assignment_at_snap",
		"blitzing",
		"quick_pressure",
		"unblocked_pressure",
		"time_to_pressure",
		"time_to_qb_hurry",
		"sack",
	]].copy()
	defense_players = defense_players[defense_players["team_abbr"] != defense_players["possession_team"]].copy()
	defense_players["is_press"] = defense_players["coverage_assignment_at_snap"].fillna("").str.contains("PRESS", case=False)
	defense_players["is_pressure_event"] = (
		defense_players["quick_pressure"].fillna(False).astype(bool)
		| defense_players["unblocked_pressure"].fillna(False).astype(bool)
		| defense_players["time_to_pressure"].notna()
		| defense_players["time_to_qb_hurry"].notna()
		| defense_players["sack"].fillna(False).astype(bool)
	)

	press_rate = defense_players.groupby("team_abbr", as_index=False).agg(
		def_press_rate=("is_press", "mean"),
	)

	pressure_play = (
		defense_players.groupby(["team_abbr", "game_id", "play_id", "blitzing"], as_index=False)
		.agg(any_pressure=("is_pressure_event", "max"))
	)
	pressure_play["simulated_pressure_play"] = (~pressure_play["blitzing"].fillna(False).astype(bool)) & pressure_play["any_pressure"].astype(bool)
	sim_pressure_rate = pressure_play.groupby("team_abbr", as_index=False).agg(
		def_simulated_pressure_rate=("simulated_pressure_play", "mean"),
	)

	qb_run_rows = player_play[["team_abbr", "possession_team", "lined_up_position", "rush_yards"]].copy()
	qb_run_rows = qb_run_rows[qb_run_rows["team_abbr"] == qb_run_rows["possession_team"]]
	qb_run_rows["is_designed_qb_run_proxy"] = qb_run_rows["lined_up_position"].eq("QB") & qb_run_rows["rush_yards"].notna()
	qb_run_rate = qb_run_rows.groupby("team_abbr", as_index=False).agg(
		off_qb_run_rate_proxy=("is_designed_qb_run_proxy", "mean"),
	)

	offense_metrics = offense.groupby("team_abbr", as_index=False).agg(
		off_pass_rate=("is_pass", "mean"),
		off_pass_rate_over_expected=("pass_over_expected", "mean"),
		off_shotgun_rate=("is_shotgun", "mean"),
		off_motion_rate=("is_motion", "mean"),
		off_play_action_rate=("is_play_action", "mean"),
		off_empty_rate=("is_empty", "mean"),
		off_3x1_rate=("is_3x1", "mean"),
		off_explosive_rate=("is_explosive", "mean"),
		off_avg_depth_of_target=("pass_length", "mean"),
		off_avg_epa=("expected_points_added", "mean"),
		off_tempo_seconds_between_plays=("seconds_between_plays", "mean"),
		off_fourth_down_rate=("is_fourth_down", "mean"),
		off_fourth_short_rate=("is_fourth_short", "mean"),
	)

	fourth_only = (
		offense.groupby("team_abbr")["is_fourth_down"]
		.sum()
		.rename("fourth_down_plays")
		.reset_index()
	)
	fourth_short_only = (
		offense.groupby("team_abbr")["is_fourth_short"]
		.sum()
		.rename("fourth_short_plays")
		.reset_index()
	)
	offense_metrics = offense_metrics.merge(fourth_only, on="team_abbr", how="left")
	offense_metrics = offense_metrics.merge(fourth_short_only, on="team_abbr", how="left")
	offense_metrics["off_fourth_short_given_fourth_rate"] = np.where(
		offense_metrics["fourth_down_plays"] > 0,
		offense_metrics["fourth_short_plays"] / offense_metrics["fourth_down_plays"],
		0.0,
	)
	offense_metrics = offense_metrics.drop(columns=["fourth_down_plays", "fourth_short_plays"])
	offense_metrics = offense_metrics.merge(qb_run_rate, on="team_abbr", how="left")

	defense_metrics = defense.groupby("team_abbr", as_index=False).agg(
		def_blitz_rate=("is_blitz", "mean"),
		def_man_rate=("is_man", "mean"),
		def_single_high_rate=("is_single_high", "mean"),
		def_two_high_rate=("is_two_high", "mean"),
		def_epa_allowed=("expected_points_added", "mean"),
	)
	defense_metrics = defense_metrics.merge(press_rate, on="team_abbr", how="left")
	defense_metrics = defense_metrics.merge(sim_pressure_rate, on="team_abbr", how="left")

	team_playstyle = offense_metrics.merge(defense_metrics, on="team_abbr", how="inner")
	team_playstyle = team_playstyle.fillna(team_playstyle.median(numeric_only=True))
	return team_playstyle


def build_defensive_cluster_features(player_play: pd.DataFrame) -> pd.DataFrame:
	play_cols = [
		"game_id",
		"play_id",
		"team_abbr",
		"possession_team",
		"blitzing",
		"team_coverage_man_zone",
		"team_coverage_type",
	]
	defense_play = player_play[play_cols].copy()
	defense_play = defense_play[defense_play["team_abbr"] != defense_play["possession_team"]]
	defense_play = defense_play.drop_duplicates(subset=["game_id", "play_id", "team_abbr"])

	defense_play["man_coverage"] = defense_play["team_coverage_man_zone"].eq("MAN_COVERAGE")
	defense_play["mofc"] = defense_play["team_coverage_type"].isin(["COVER_1_MAN", "COVER_3_ZONE"])
	defense_play["blitz"] = defense_play["blitzing"].fillna(False).astype(bool)

	# Player-level defensive personnel counts per play.
	def_players = player_play[["game_id", "play_id", "team_abbr", "possession_team", "lined_up_position"]].copy()
	def_players = def_players[def_players["team_abbr"] != def_players["possession_team"]]

	db_positions = {"CB", "DB", "FS", "SS", "S", "NB"}
	front_positions = {"DE", "DT", "NT", "DL", "EDGE", "LB", "ILB", "OLB", "MLB"}

	def_players["is_db"] = def_players["lined_up_position"].isin(db_positions)
	def_players["is_front"] = def_players["lined_up_position"].isin(front_positions)

	play_personnel = (
		def_players.groupby(["game_id", "play_id", "team_abbr"], as_index=False)
		.agg(db_count=("is_db", "sum"), front_count=("is_front", "sum"))
	)
	# Proxies: heavy box when 7+ front defenders; sub-package when 5+ DBs.
	play_personnel["heavy_box"] = play_personnel["front_count"] >= 7
	play_personnel["sub_package"] = play_personnel["db_count"] >= 5

	defense_play = defense_play.merge(
		play_personnel[["game_id", "play_id", "team_abbr", "heavy_box", "sub_package"]],
		on=["game_id", "play_id", "team_abbr"],
		how="left",
	)
	defense_play["heavy_box"] = defense_play["heavy_box"].fillna(False)
	defense_play["sub_package"] = defense_play["sub_package"].fillna(False)

	team_def = defense_play.groupby("team_abbr", as_index=False).agg(
		man_coverage_rate=("man_coverage", "mean"),
		mofc_rate=("mofc", "mean"),
		blitz_rate=("blitz", "mean"),
		heavy_box_rate=("heavy_box", "mean"),
		sub_package_usage=("sub_package", "mean"),
	)
	return team_def


def run_defensive_kmeans_clusters(team_def: pd.DataFrame, k: int = 6) -> pd.DataFrame:
	feature_cols = [
		"man_coverage_rate",
		"mofc_rate",
		"blitz_rate",
		"heavy_box_rate",
		"sub_package_usage",
	]
	X = team_def[feature_cols].copy()
	X = X.fillna(X.median(numeric_only=True))
	X_scaled = StandardScaler().fit_transform(X)

	model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=30)
	labels = model.fit_predict(X_scaled)

	out = team_def.copy()
	out["def_cluster"] = labels

	# Stable ordering for readability: largest cluster gets id 0, etc.
	sizes = out["def_cluster"].value_counts().sort_values(ascending=False)
	relabel = {old: new for new, old in enumerate(sizes.index.tolist())}
	out["def_cluster"] = out["def_cluster"].map(relabel)
	return out


def report_defensive_clusters(clustered_def: pd.DataFrame) -> None:
	print("\nDefensive Playstyle Clusters (k=6)")
	for cluster_id in sorted(clustered_def["def_cluster"].unique()):
		sub = clustered_def[clustered_def["def_cluster"] == cluster_id].copy()
		teams = sorted(sub["team_abbr"].tolist())
		print(f"\n{cluster_id}. Cluster ({len(teams)} teams)")
		print(", ".join(teams))
		print(f"- Man coverage: {sub['man_coverage_rate'].mean() * 100:.0f}%")
		print(f"- Middle closed: {sub['mofc_rate'].mean() * 100:.0f}%")
		print(f"- Blitz rate: {sub['blitz_rate'].mean() * 100:.0f}%")
		print(f"- Heavy box: {sub['heavy_box_rate'].mean() * 100:.0f}%")
		print(f"- Sub-package usage: {sub['sub_package_usage'].mean() * 100:.0f}%")


def build_player_wp_delta_target(player_play: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
	pp_cols = [
		"game_id",
		"nfl_id",
		"team_abbr",
		"pre_snap_home_team_win_probability",
		"pre_snap_visitor_team_win_probability",
		"home_team_win_probability_added",
		"visitor_team_win_probility_added",
	]
	g_cols = ["game_id", "home_team_abbr", "visitor_team_abbr"]

	merged = player_play[pp_cols].merge(games[g_cols], on="game_id", how="left", validate="many_to_one")

	merged["player_team_wp_pre"] = np.where(
		merged["team_abbr"] == merged["home_team_abbr"],
		merged["pre_snap_home_team_win_probability"],
		np.where(
			merged["team_abbr"] == merged["visitor_team_abbr"],
			merged["pre_snap_visitor_team_win_probability"],
			np.nan,
		),
	)
	merged["player_team_wp_added"] = np.where(
		merged["team_abbr"] == merged["home_team_abbr"],
		merged["home_team_win_probability_added"],
		np.where(
			merged["team_abbr"] == merged["visitor_team_abbr"],
			merged["visitor_team_win_probility_added"],
			np.nan,
		),
	)
	merged["player_team_wp_post"] = merged["player_team_wp_pre"] + merged["player_team_wp_added"]
	merged["player_team_wp_delta"] = merged["player_team_wp_post"] - merged["player_team_wp_pre"]

	player_target = (
		merged.groupby(["nfl_id", "team_abbr"], as_index=False)
		.agg(
			snap_rows=("player_team_wp_delta", "size"),
			avg_wp_delta_per_snap=("player_team_wp_delta", "mean"),
		)
	)
	player_target = player_target[player_target["snap_rows"] >= MIN_SNAPS_THRESHOLD].copy()
	player_target["impact_pct_points_per_snap"] = player_target["avg_wp_delta_per_snap"] * 100.0
	return player_target


def choose_k_by_silhouette_kmeans(X_scaled: np.ndarray, k_values: Iterable[int]) -> tuple[int, dict[int, float]]:
	scores: dict[int, float] = {}
	for k in k_values:
		model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
		labels = model.fit_predict(X_scaled)
		scores[k] = silhouette_score(X_scaled, labels)
	best_k = max(scores, key=scores.get)
	return best_k, scores


def choose_k_by_silhouette_hierarchical(X_scaled: np.ndarray, k_values: Iterable[int]) -> tuple[int, dict[int, float]]:
	scores: dict[int, float] = {}
	for k in k_values:
		model = AgglomerativeClustering(n_clusters=k, linkage="ward")
		labels = model.fit_predict(X_scaled)
		scores[k] = silhouette_score(X_scaled, labels)
	best_k = max(scores, key=scores.get)
	return best_k, scores


def cluster_teams_by_playstyle(team_playstyle: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[int, float]]:
	feature_cols = [c for c in team_playstyle.columns if c != "team_abbr"]
	feature_frame = team_playstyle[feature_cols].copy()
	feature_frame = feature_frame.fillna(feature_frame.median(numeric_only=True))

	scaler = StandardScaler()
	X_scaled = scaler.fit_transform(feature_frame)

	best_k, scores = choose_k_by_silhouette_hierarchical(X_scaled, CLUSTER_RANGE)
	cluster_model = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
	cluster_labels = cluster_model.fit_predict(X_scaled)

	clustered = team_playstyle.copy()
	clustered["playstyle_cluster"] = cluster_labels
	return clustered, feature_cols, scores


def build_team_combine_profiles(player_play: pd.DataFrame, combine: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
	player_team = (
		player_play.groupby(["nfl_id", "team_abbr"], as_index=False)
		.size()
		.sort_values(["nfl_id", "size"], ascending=[True, False])
		.drop_duplicates(subset=["nfl_id"])
		.rename(columns={"size": "snap_rows"})
	)
	player_team = player_team[player_team["snap_rows"] >= MIN_SNAPS_THRESHOLD]

	combine_metrics = [
		"combine_height",
		"combine_weight",
		"hand_size",
		"arm_length",
		"wing_span",
		"ten_yd_split",
		"forty",
		"vertical",
		"broad_jump",
		"three_cone",
		"short_shuttle",
		"bench_reps",
		"ngs_athleticism_score",
		"ngs_college_production_score",
		"ngs_final_score",
	]

	player_combine = player_team.merge(
		combine[["nfl_id", *combine_metrics]],
		on="nfl_id",
		how="inner",
	)
	player_combine = player_combine[player_combine[combine_metrics].notna().any(axis=1)].copy()

	team_profiles = player_combine.groupby("team_abbr", as_index=False)[combine_metrics].mean()
	return team_profiles, combine_metrics


def build_player_combine_clustering_frame(
	player_play: pd.DataFrame,
	combine: pd.DataFrame,
	combine_metrics: list[str],
) -> pd.DataFrame:
	player_team = (
		player_play.groupby(["nfl_id", "team_abbr"], as_index=False)
		.size()
		.sort_values(["nfl_id", "size"], ascending=[True, False])
		.drop_duplicates(subset=["nfl_id"])
		.rename(columns={"size": "snap_rows"})
	)
	player_team = player_team[player_team["snap_rows"] >= MIN_SNAPS_THRESHOLD]

	player_combine = player_team.merge(
		combine[["nfl_id", *combine_metrics]],
		on="nfl_id",
		how="inner",
	)
	player_combine = player_combine[player_combine[combine_metrics].notna().any(axis=1)].copy()
	return player_combine


def cluster_players_by_combine(
	player_combine: pd.DataFrame,
	combine_metrics: list[str],
) -> tuple[pd.DataFrame, dict[int, float]]:
	feature_frame = player_combine[combine_metrics].copy()
	feature_frame = feature_frame.fillna(feature_frame.median(numeric_only=True))

	scaler = StandardScaler()
	X_scaled = scaler.fit_transform(feature_frame)

	best_k, scores = choose_k_by_silhouette_kmeans(X_scaled, CLUSTER_RANGE)
	cluster_model = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=20)
	labels = cluster_model.fit_predict(X_scaled)

	clustered = player_combine.copy()
	clustered["combine_cluster"] = labels
	return clustered, scores


def report_cluster_results(clustered_teams: pd.DataFrame, silhouette_scores: dict[int, float]) -> None:
	print("\nTeam Playstyle Clustering")
	print("Silhouette scores by k:")
	for k in sorted(silhouette_scores):
		print(f"  k={k}: {silhouette_scores[k]:.4f}")

	chosen_k = clustered_teams["playstyle_cluster"].nunique()
	print(f"Chosen clusters: {chosen_k}")

	print("\nTeams by cluster:")
	for cluster_id in sorted(clustered_teams["playstyle_cluster"].unique()):
		teams = sorted(clustered_teams.loc[clustered_teams["playstyle_cluster"] == cluster_id, "team_abbr"].tolist())
		print(f"  Cluster {cluster_id}: {', '.join(teams)}")


def report_combine_fit_by_cluster(
	clustered_teams: pd.DataFrame,
	team_profiles: pd.DataFrame,
	combine_metrics: list[str],
) -> None:
	joined = clustered_teams[["team_abbr", "playstyle_cluster"]].merge(
		team_profiles,
		on="team_abbr",
		how="inner",
	)
	if joined.empty:
		print("\nNo overlap between clustered teams and team combine profiles.")
		return

	league_means = joined[combine_metrics].mean()
	league_stds = joined[combine_metrics].std().replace(0, np.nan)
	cluster_means = joined.groupby("playstyle_cluster")[combine_metrics].mean()
	cluster_z = (cluster_means - league_means) / league_stds

	print("\nCombine-metric fit by playstyle cluster")
	for cluster_id in cluster_z.index:
		z_row = cluster_z.loc[cluster_id].dropna()
		if z_row.empty:
			continue
		top = z_row.reindex(z_row.abs().sort_values(ascending=False).head(5).index)
		print(f"\nCluster {cluster_id} standout combine metrics (z-score vs league):")
		for metric, value in top.items():
			print(f"  {metric}: {value:+.2f}")


def report_player_team_cluster_alignment(
	player_combine_clustered: pd.DataFrame,
	clustered_teams: pd.DataFrame,
) -> None:
	joined = player_combine_clustered[["nfl_id", "team_abbr", "combine_cluster"]].merge(
		clustered_teams[["team_abbr", "playstyle_cluster"]],
		on="team_abbr",
		how="inner",
	)

	if joined.empty:
		print("\nNo overlap for player-cluster to team-cluster alignment analysis.")
		return

	contingency = pd.crosstab(joined["combine_cluster"], joined["playstyle_cluster"])

	# Purity proxy: for each combine cluster, how concentrated it is in one team cluster.
	row_totals = contingency.sum(axis=1)
	row_max = contingency.max(axis=1)
	cluster_purity = (row_max / row_totals).sort_values(ascending=False)
	weighted_purity = float(row_max.sum() / row_totals.sum())

	nmi = normalized_mutual_info_score(joined["combine_cluster"], joined["playstyle_cluster"])
	ari = adjusted_rand_score(joined["combine_cluster"], joined["playstyle_cluster"])

	print("\nPlayer Combine Cluster vs Team Playstyle Cluster Alignment")
	print(f"Players in alignment sample: {len(joined)}")
	print(f"NMI (0-1, higher means stronger association): {nmi:.4f}")
	print(f"ARI (chance-adjusted agreement): {ari:.4f}")
	print(f"Weighted purity (same-cluster concentration): {weighted_purity:.4f}")

	print("\nContingency table (rows=combine clusters, cols=team playstyle clusters):")
	print(contingency.to_string())

	print("\nPer-combine-cluster max share in a single team cluster:")
	for cluster_id, purity in cluster_purity.items():
		print(f"  Combine cluster {cluster_id}: {purity:.3f}")


def compute_eta_squared_for_groups(values: pd.Series, groups: pd.Series) -> float:
	frame = pd.DataFrame({"value": values, "group": groups}).dropna()
	if frame.empty or frame["group"].nunique() < 2:
		return float("nan")

	overall_mean = frame["value"].mean()
	group_stats = frame.groupby("group")["value"].agg(["mean", "size"]) 
	ss_between = ((group_stats["mean"] - overall_mean) ** 2 * group_stats["size"]).sum()
	ss_total = ((frame["value"] - overall_mean) ** 2).sum()
	if ss_total == 0:
		return 0.0
	return float(ss_between / ss_total)


def report_path_to_impact_correlation(
	player_combine_clustered: pd.DataFrame,
	clustered_teams: pd.DataFrame,
	player_target: pd.DataFrame,
) -> None:
	path_df = player_combine_clustered[["nfl_id", "team_abbr", "combine_cluster"]].merge(
		clustered_teams[["team_abbr", "playstyle_cluster"]],
		on="team_abbr",
		how="inner",
	)
	path_df = path_df.merge(
		player_target[["nfl_id", "team_abbr", "impact_pct_points_per_snap", "snap_rows"]],
		on=["nfl_id", "team_abbr"],
		how="inner",
	)

	if path_df.empty:
		print("\nNo data available to test path-to-impact correlation.")
		return

	path_df["path_cluster"] = (
		"c" + path_df["combine_cluster"].astype(str) + "_t" + path_df["playstyle_cluster"].astype(str)
	)

	eta_sq = compute_eta_squared_for_groups(
		path_df["impact_pct_points_per_snap"],
		path_df["path_cluster"],
	)

	path_stats = (
		path_df.groupby("path_cluster", as_index=False)
		.agg(
			players=("nfl_id", "nunique"),
			avg_impact_pct_points_per_snap=("impact_pct_points_per_snap", "mean"),
			median_impact_pct_points_per_snap=("impact_pct_points_per_snap", "median"),
		)
		.sort_values("players", ascending=False)
	)

	print("\nPath (combine-cluster -> team-playstyle-cluster) vs Snap Win% Delta")
	print(f"Players in sample: {path_df['nfl_id'].nunique()}")
	print(f"Observed paths: {path_df['path_cluster'].nunique()}")
	print(f"Eta^2 (path explains share of variance): {eta_sq:.4f}")

	print("\nPath-level impact summary:")
	print(path_stats.to_string(index=False))


def main() -> None:
	data_dir = load_competition_data()
	player_play, combine, games = load_core_tables(data_dir)

	team_def = build_defensive_cluster_features(player_play)
	clustered_def = run_defensive_kmeans_clusters(team_def, k=6)
	report_defensive_clusters(clustered_def)

	team_playstyle = build_team_playstyle_features(player_play)
	clustered_teams, _playstyle_features, silhouette_scores = cluster_teams_by_playstyle(team_playstyle)
	report_cluster_results(clustered_teams, silhouette_scores)

	team_profiles, combine_metrics = build_team_combine_profiles(player_play, combine)
	report_combine_fit_by_cluster(clustered_teams, team_profiles, combine_metrics)

	player_combine = build_player_combine_clustering_frame(player_play, combine, combine_metrics)
	player_combine_clustered, player_silhouette_scores = cluster_players_by_combine(player_combine, combine_metrics)

	print("\nPlayer Combine Clustering")
	print("Silhouette scores by k:")
	for k in sorted(player_silhouette_scores):
		print(f"  k={k}: {player_silhouette_scores[k]:.4f}")
	print(f"Chosen clusters: {player_combine_clustered['combine_cluster'].nunique()}")

	report_player_team_cluster_alignment(player_combine_clustered, clustered_teams)

	player_target = build_player_wp_delta_target(player_play, games)
	report_path_to_impact_correlation(player_combine_clustered, clustered_teams, player_target)


if __name__ == "__main__":
	main()