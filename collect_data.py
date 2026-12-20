"""
서울 열대야 둔감화 분석 프로젝트 — 공개 데이터 수집 및 병합 스크립트
=====================================================================
21501755 AI and Data Analysis Practice — Final Tutorial
작성자: 고강현 (20252608), 박민수 (20253278)

이 스크립트는 별도의 유료 인증이나 API 키 없이 누구나 재현 가능한
4대 공개 데이터 소스를 수집해 `data/` 폴더에 CSV로 저장하고 통합 패널을 생성합니다.

1. 서울 기상 데이터 (Open-Meteo Historical Weather API, ERA5 재분석)
   - 장기 일별 기온 (1980~2026): 기후 변화 기준선 및 47년 추세 분석용
   - 여름철(6~9월) 시간별 기온·습도·체감온도 (2016~2026):
     기상청 공식 정의(당일 18:01 ~ 익일 09:00 밤최저기온 >= 25.0°C)에 맞춘
     정밀 열대야 판정 및 연속 열대야 일수(streak) 산출용
2. 한국어 뉴스 보도 빈도 (Google News RSS, hl=ko&gl=KR, 2016~2026 여름철)
   - 키워드: "서울 열대야" (주간 분할 조회로 일별 기사 건수 및 참여 언론사 수 집계)
3. 대중 조회수·관심도 (Wikimedia REST Pageviews API, 2016~2026 여름철)
   - 한국어 위키백과(`ko.wikipedia.org`) 실제 사용자(`user`, 봇 제외) 일별 조회수
   - 문서: 열대야, 폭염, 열사병, 에어컨
4. 온라인 커뮤니티 기온·더위 게시글 빈도 (Arctic Shift Reddit Archive API, 2016~2026 여름철)
   - r/korea, r/seoul 커뮤니티의 여름철 더위·열대야·기온 관련 일별 게시글 수 및 댓글·추천 참여도
   - (선택) `data/community_posts_custom.csv`가 있으면 우선 반영
5. [선택] 네이버 데이터랩 통합검색어 트렌드 API (환경변수 설정 시 자동 수집)

실행 방법:
    python collect_data.py
"""

from __future__ import annotations

import email.utils
import os
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SEOUL_LAT = 37.5665
SEOUL_LON = 126.9780
TIMEZONE = "Asia/Seoul"
START_YEAR_PANEL = 2016
END_YEAR_PANEL = 2026
LONG_TERM_START = "1980-01-01"
LONG_TERM_END = "2026-10-31"

USER_AGENT = "SeoulTropicalNightsTutorial/1.0 (Soongsil Univ AI & Data Analysis Practice)"


def request_with_retry(
    url: str,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    method: str = "GET",
    json_body: Optional[dict] = None,
    retries: int = 3,
    backoff: float = 2.0,
    timeout: int = 30,
) -> Optional[requests.Response]:
    """HTTP 요청 실패 시 지수 백오프로 재시도하여 Response 객체를 반환합니다."""
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)

    for attempt in range(1, retries + 1):
        try:
            if method.upper() == "POST":
                resp = requests.post(
                    url, params=params, headers=req_headers, json=json_body, timeout=timeout
                )
            else:
                resp = requests.get(url, params=params, headers=req_headers, timeout=timeout)

            if resp.status_code == 200:
                return resp
            print(f"[경고] HTTP {resp.status_code} ({url}) - 시도 {attempt}/{retries}")
        except requests.RequestException as exc:
            print(f"[경고] 요청 오류 ({exc}) - 시도 {attempt}/{retries}")
        time.sleep(backoff * attempt)
    return None


def request_json_with_retry(
    url: str,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    method: str = "GET",
    json_body: Optional[dict] = None,
    retries: int = 3,
    backoff: float = 2.0,
    timeout: int = 30,
) -> Optional[dict]:
    """HTTP 요청 후 JSON으로 파싱하여 반환합니다."""
    resp = request_with_retry(
        url,
        params=params,
        headers=headers,
        method=method,
        json_body=json_body,
        retries=retries,
        backoff=backoff,
        timeout=timeout,
    )
    if resp is None:
        return None
    try:
        return resp.json()
    except ValueError:
        return None


def fetch_seoul_daily_long_term() -> pd.DataFrame:
    """Open-Meteo ERA5 재분석 API로 1980~2026년 서울 일별 기상 데이터를 수집합니다."""
    out_path = DATA_DIR / "seoul_weather_daily_1980_2026.csv"
    if out_path.exists():
        print(f"[캐시 사용] {out_path.name}")
        return pd.read_csv(out_path, parse_dates=["date"])

    print("[1/5] Open-Meteo 장기 일별 기온 데이터(1980~2026) 수집 중...")
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": SEOUL_LAT,
        "longitude": SEOUL_LON,
        "start_date": LONG_TERM_START,
        "end_date": LONG_TERM_END,
        "daily": ",".join(
            [
                "temperature_2m_min",
                "temperature_2m_max",
                "temperature_2m_mean",
                "apparent_temperature_min",
                "apparent_temperature_max",
                "precipitation_sum",
            ]
        ),
        "timezone": TIMEZONE,
    }
    payload = request_json_with_retry(url, params=params, timeout=60)
    if not payload or "daily" not in payload:
        raise RuntimeError("Open-Meteo 일별 기상 데이터 수집에 실패했습니다.")

    df = pd.DataFrame(payload["daily"]).rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.day_of_year
    df["is_tropical_daily_proxy"] = (df["temperature_2m_min"] >= 25.0).astype(int)
    df["is_heatwave_day"] = (df["temperature_2m_max"] >= 33.0).astype(int)

    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"   -> 저장 완료: {out_path} ({len(df):,}행)")
    return df


def fetch_seoul_nocturnal_summer(
    start_year: int = START_YEAR_PANEL, end_year: int = END_YEAR_PANEL
) -> pd.DataFrame:
    """
    기상청 공식 열대야 정의(당일 18:01 ~ 익일 09:00 밤최저기온 >= 25.0°C)를
    정확히 구현하기 위해 여름철(6~9월) 시간별 기상 데이터를 수집·파싱합니다.
    """
    out_path = DATA_DIR / "seoul_nocturnal_summer_2016_2026.csv"
    expected_years = list(range(start_year, end_year + 1))
    yearly_records: List[pd.DataFrame] = []
    missing_years = expected_years

    if out_path.exists():
        cached = pd.read_csv(out_path, parse_dates=["date"])
        cached_years = set(cached["year"].unique().tolist())
        missing_years = [y for y in expected_years if y not in cached_years]
        if not missing_years:
            print(f"[캐시 사용] {out_path.name} ({start_year}~{end_year} 전체 완료)")
            return cached
        print(f"[2/5] 누락된 연도({missing_years}) 시간별 기상 데이터 추가 수집 중...")
        yearly_records.append(cached)
    else:
        print(f"[2/5] Open-Meteo 여름철 시간별 데이터({start_year}~{end_year}) 수집 및 밤최저기온 파싱 중...")

    url = "https://archive-api.open-meteo.com/v1/archive"

    for year in missing_years:
        params = {
            "latitude": SEOUL_LAT,
            "longitude": SEOUL_LON,
            "start_date": f"{year}-06-01",
            "end_date": f"{year}-10-01",
            "hourly": "temperature_2m,relative_humidity_2m,apparent_temperature",
            "timezone": TIMEZONE,
        }
        payload = request_json_with_retry(url, params=params, retries=4, backoff=3.0, timeout=45)
        if not payload or "hourly" not in payload:
            print(f"   [경고] {year}년 시간별 데이터 수집 실패, 건너뜀")
            continue

        hdf = pd.DataFrame(payload["hourly"])
        hdf["timestamp"] = pd.to_datetime(hdf["time"])
        hdf["hour"] = hdf["timestamp"].dt.hour

        night_mask = (hdf["hour"] >= 18) | (hdf["hour"] <= 9)
        night_df = hdf.loc[night_mask].copy()
        night_df["date"] = np.where(
            night_df["hour"] >= 18,
            night_df["timestamp"].dt.normalize(),
            (night_df["timestamp"] - pd.Timedelta(days=1)).dt.normalize(),
        )
        night_df["date"] = pd.to_datetime(night_df["date"])
        night_df = night_df[
            (night_df["date"] >= f"{year}-06-01") & (night_df["date"] <= f"{year}-09-30")
        ]

        agg = (
            night_df.groupby("date", as_index=False)
            .agg(
                night_min_temp=("temperature_2m", "min"),
                night_mean_temp=("temperature_2m", "mean"),
                night_mean_humidity=("relative_humidity_2m", "mean"),
                night_min_apparent_temp=("apparent_temperature", "min"),
            )
            .sort_values("date")
            .reset_index(drop=True)
        )

        day_max = (
            hdf.assign(date=hdf["timestamp"].dt.normalize())
            .groupby("date", as_index=False)
            .agg(
                day_max_temp=("temperature_2m", "max"),
                day_max_apparent_temp=("apparent_temperature", "max"),
            )
        )
        agg = agg.merge(day_max, on="date", how="left")

        agg["year"] = year
        agg["month"] = agg["date"].dt.month
        agg["day_of_year"] = agg["date"].dt.day_of_year
        agg["is_tropical_night"] = (agg["night_min_temp"] >= 25.0).astype(int)
        agg["is_heatwave"] = (agg["day_max_temp"] >= 33.0).astype(int)
        agg["tropical_intensity"] = np.maximum(0.0, agg["night_min_temp"] - 25.0)

        streak = 0
        streaks = []
        for flag in agg["is_tropical_night"]:
            streak = streak + 1 if flag == 1 else 0
            streaks.append(streak)
        agg["tropical_streak"] = streaks
        agg["cum_tropical_days"] = agg["is_tropical_night"].cumsum()

        yearly_records.append(agg)
        print(
            f"   -> {year}년 완료: 열대야 {agg['is_tropical_night'].sum()}일 "
            f"(최장 연속 {agg['tropical_streak'].max()}일)"
        )
        time.sleep(1.5)

    result = (
        pd.concat(yearly_records, ignore_index=True)
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    result.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"   -> 저장 완료: {out_path} ({len(result):,}행)")
    return result


def fetch_wikimedia_pageviews(
    articles: Optional[List[str]] = None,
    start_year: int = START_YEAR_PANEL,
    end_year: int = END_YEAR_PANEL,
) -> pd.DataFrame:
    """
    Wikimedia REST Pageviews API로 한국어 위키백과 주요 여름철 키워드의
    일별 실제 사용자(user, 봇 제외) 조회수를 수집합니다.
    """
    out_path = DATA_DIR / "wiki_pageviews_summer_2016_2026.csv"
    if out_path.exists():
        print(f"[캐시 사용] {out_path.name}")
        return pd.read_csv(out_path, parse_dates=["date"])

    if articles is None:
        articles = ["열대야", "폭염", "열사병", "에어컨"]

    print("[3/5] Wikimedia 한국어 위키백과 일별 사용자 조회수(2016~2026) 수집 중...")
    start_str = f"{start_year}0601"
    end_str = f"{end_year}0930"
    merged: Optional[pd.DataFrame] = None

    col_map = {
        "열대야": "wiki_views_tropical_night",
        "폭염": "wiki_views_heatwave",
        "열사병": "wiki_views_heatstroke",
        "에어컨": "wiki_views_ac",
    }

    for article in articles:
        encoded = urllib.parse.quote(article, safe="")
        url = (
            "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
            f"ko.wikipedia/all-access/user/{encoded}/daily/{start_str}/{end_str}"
        )
        payload = request_json_with_retry(url, timeout=30)
        if not payload or "items" not in payload:
            print(f"   [경고] '{article}' 조회수 수집 실패")
            continue

        rows = [
            {
                "date": pd.to_datetime(item["timestamp"][:8], format="%Y%m%d"),
                col_map.get(article, f"wiki_views_{article}"): item["views"],
            }
            for item in payload["items"]
        ]
        adf = pd.DataFrame(rows)
        adf = adf[adf["date"].dt.month.isin([6, 7, 8, 9])].reset_index(drop=True)
        merged = adf if merged is None else merged.merge(adf, on="date", how="outer")
        print(f"   -> '{article}' 수집 완료 ({len(adf):,}일)")
        time.sleep(0.3)

    if merged is None:
        raise RuntimeError("Wikimedia 조회수 수집에 실패했습니다.")

    merged = merged.sort_values("date").reset_index(drop=True)
    merged.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"   -> 저장 완료: {out_path} ({len(merged):,}행)")
    return merged


def fetch_korean_news_google_rss(
    start_year: int = START_YEAR_PANEL, end_year: int = END_YEAR_PANEL
) -> pd.DataFrame:
    """
    Google News RSS(한국어 에디션 hl=ko&gl=KR&ceid=KR:ko)를 주간 단위로 조회하여
    2016~2026년 여름철(6~9월) '서울 열대야' 관련 한국어 뉴스 일별 기사 빈도와
    참여 언론사 수를 수집합니다. (별도 API 키 불필요)
    """
    out_path = DATA_DIR / "korean_news_summer_2016_2026.csv"
    if out_path.exists():
        print(f"[캐시 사용] {out_path.name}")
        return pd.read_csv(out_path, parse_dates=["date"])

    print(f"[4/5] Google News RSS 한국어 뉴스 보도 빈도({start_year}~{end_year} 여름철) 수집 중...")
    base_url = "https://news.google.com/rss/search"
    seen_links: set[str] = set()
    article_rows: List[dict] = []

    for year in range(start_year, end_year + 1):
        # 주간(7일) 단위로 분할 요청하여 RSS 100건 상한 클리핑을 최소화
        window_starts = pd.date_range(f"{year}-06-01", f"{year}-09-30", freq="7D")
        year_count = 0
        for ws in window_starts:
            we = min(ws + pd.Timedelta(days=7), pd.Timestamp(f"{year}-10-01"))
            query = f"서울 열대야 after:{ws.strftime('%Y-%m-%d')} before:{we.strftime('%Y-%m-%d')}"
            params = {
                "q": query,
                "hl": "ko",
                "gl": "KR",
                "ceid": "KR:ko",
            }
            resp = request_with_retry(base_url, params=params, retries=2, backoff=1.5, timeout=20)
            if resp is None:
                continue
            try:
                root = ET.fromstring(resp.content)
            except ET.ParseError:
                continue

            for item in root.findall(".//item"):
                link = item.findtext("link") or item.findtext("title") or ""
                if link in seen_links:
                    continue
                pub_raw = item.findtext("pubDate")
                if not pub_raw:
                    continue
                try:
                    dt = email.utils.parsedate_to_datetime(pub_raw)
                    dt_kst = dt.astimezone(pd.Timestamp.now(tz=TIMEZONE).tzinfo)
                    pub_date = pd.Timestamp(dt_kst.date())
                except Exception:
                    continue
                if pub_date.year != year or pub_date.month not in (6, 7, 8, 9):
                    continue
                seen_links.add(link)
                source_el = item.find("source")
                source_name = source_el.text.strip() if (source_el is not None and source_el.text) else "unknown"
                article_rows.append({"date": pub_date, "source": source_name})
                year_count += 1
            time.sleep(0.15)
        print(f"   -> {year}년 한국어 뉴스 수집 완료: {year_count:,}건")

    if not article_rows:
        print("   [경고] Google News RSS에서 기사를 수집하지 못했습니다.")
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "news_tropical_articles": pd.Series(dtype="float64"),
                "news_unique_outlets": pd.Series(dtype="float64"),
            }
        )

    adf = pd.DataFrame(article_rows)
    daily_news = (
        adf.groupby("date", as_index=False)
        .agg(
            news_tropical_articles=("source", "count"),
            news_unique_outlets=("source", "nunique"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily_news.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"   -> 저장 완료: {out_path} ({len(daily_news):,}일, 총 {int(daily_news['news_tropical_articles'].sum()):,}건)")
    return daily_news


def fetch_community_posts_arctic_shift(
    start_year: int = START_YEAR_PANEL, end_year: int = END_YEAR_PANEL
) -> pd.DataFrame:
    """
    Arctic Shift 공개 Reddit 아카이브 API로 한국·서울 커뮤니티(r/korea, r/seoul)의
    여름철 기온·더위·열대야 관련 일별 게시글 수와 댓글·추천 참여도를 수집합니다.
    (별도 API 키 불필요. 사용자 정의 `data/community_posts_custom.csv`가 있으면 우선 사용)
    """
    custom_path = DATA_DIR / "community_posts_custom.csv"
    if custom_path.exists():
        cdf = pd.read_csv(custom_path, parse_dates=["date"])
        if "community_posts" in cdf.columns:
            print(f"[추가 데이터] 사용자 커뮤니티 CSV 로드 완료 ({len(cdf):,}행)")
            return cdf

    out_path = DATA_DIR / "community_posts_summer_2016_2026.csv"
    if out_path.exists():
        print(f"[캐시 사용] {out_path.name}")
        return pd.read_csv(out_path, parse_dates=["date"])

    print(f"[5/5] 온라인 커뮤니티(r/korea, r/seoul) 여름철 기온·더위 게시글({start_year}~{end_year}) 수집 중...")
    base_url = "https://arctic-shift.photon-reddit.com/api/posts/search"
    subreddits = ["korea", "seoul"]
    keywords = ["heat", "humid", "hot", "weather", "summer", "aircon"]
    seen_ids: set[str] = set()
    post_rows: List[dict] = []

    for year in range(start_year, end_year + 1):
        year_count = 0
        for sub in subreddits:
            for kw in keywords:
                params = {
                    "subreddit": sub,
                    "query": kw,
                    "after": f"{year}-06-01",
                    "before": f"{year}-10-01",
                    "limit": 100,
                }
                payload = request_json_with_retry(base_url, params=params, retries=2, backoff=1.5, timeout=25)
                if not payload or "data" not in payload:
                    continue
                for post in payload["data"]:
                    pid = str(post.get("id", ""))
                    if not pid or pid in seen_ids:
                        continue
                    utc_ts = post.get("created_utc")
                    if not utc_ts:
                        continue
                    dt = pd.to_datetime(utc_ts, unit="s", utc=True).tz_convert(TIMEZONE)
                    if dt.year != year or dt.month not in (6, 7, 8, 9):
                        continue
                    seen_ids.add(pid)
                    post_rows.append(
                        {
                            "date": pd.Timestamp(dt.date()),
                            "score": float(post.get("score", 0) or 0),
                            "num_comments": float(post.get("num_comments", 0) or 0),
                        }
                    )
                    year_count += 1
                time.sleep(0.2)
        print(f"   -> {year}년 커뮤니티 게시글 수집 완료: {year_count:,}건")

    if not post_rows:
        print("   [경고] 커뮤니티 API 응답이 비어 있어 빈 수치형 프레임을 반환합니다.")
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "community_posts": pd.Series(dtype="float64"),
                "community_engagement": pd.Series(dtype="float64"),
            }
        )

    pdf = pd.DataFrame(post_rows)
    pdf["engagement"] = pdf["score"] + pdf["num_comments"]
    daily_comm = (
        pdf.groupby("date", as_index=False)
        .agg(
            community_posts=("engagement", "count"),
            community_engagement=("engagement", "sum"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily_comm.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"   -> 저장 완료: {out_path} ({len(daily_comm):,}일, 총 {int(daily_comm['community_posts'].sum()):,}건)")
    return daily_comm


def fetch_naver_datalab_optional(
    start_year: int = START_YEAR_PANEL, end_year: int = END_YEAR_PANEL
) -> Optional[pd.DataFrame]:
    """[선택] 네이버 데이터랩 API 키 설정 시 통합검색어 트렌드를 추가 수집합니다."""
    out_path = DATA_DIR / "naver_datalab_summer_2016_2026.csv"
    if out_path.exists():
        print(f"[캐시 사용] {out_path.name}")
        return pd.read_csv(out_path, parse_dates=["date"])

    client_id = os.getenv("NAVER_CLIENT_ID")
    client_secret = os.getenv("NAVER_CLIENT_SECRET")
    if not client_id or not client_secret:
        return None

    print("[선택] 네이버 데이터랩 통합검색어 트렌드(2016~2026) 수집 중...")
    url = "https://openapi.naver.com/v1/datalab/search"
    headers = {
        "X-Naver-Client-Id": client_id,
        "X-Naver-Client-Secret": client_secret,
        "Content-Type": "application/json",
    }
    body = {
        "startDate": f"{start_year}-06-01",
        "endDate": f"{end_year}-09-30",
        "timeUnit": "date",
        "keywordGroups": [
            {"groupName": "naver_trend_tropical", "keywords": ["열대야", "서울 열대야"]},
            {"groupName": "naver_trend_heatwave", "keywords": ["폭염", "폭염특보"]},
            {"groupName": "naver_trend_weather", "keywords": ["서울 날씨", "오늘 밤 기온"]},
        ],
    }
    payload = request_json_with_retry(url, headers=headers, method="POST", json_body=body)
    if not payload or "results" not in payload:
        return None

    merged: Optional[pd.DataFrame] = None
    for res in payload["results"]:
        col = res["title"]
        rdf = pd.DataFrame(res["data"]).rename(columns={"period": "date", "ratio": col})
        rdf["date"] = pd.to_datetime(rdf["date"])
        rdf = rdf[rdf["date"].dt.month.isin([6, 7, 8, 9])]
        merged = rdf if merged is None else merged.merge(rdf, on="date", how="outer")

    if merged is not None:
        merged = merged.sort_values("date").reset_index(drop=True)
        merged.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"   -> 저장 완료: {out_path} ({len(merged):,}행)")
    return merged


def build_master_panel() -> pd.DataFrame:
    """수집된 모든 데이터셋을 날짜 기준으로 병합하고 파생 변수를 생성합니다."""
    daily_long = fetch_seoul_daily_long_term()
    summer_weather = fetch_seoul_nocturnal_summer()
    wiki_df = fetch_wikimedia_pageviews()
    news_df = fetch_korean_news_google_rss()
    comm_df = fetch_community_posts_arctic_shift()
    naver_df = fetch_naver_datalab_optional()

    baseline_1991_2020 = (
        daily_long[(daily_long["year"] >= 1991) & (daily_long["year"] <= 2020)]
        .groupby("day_of_year", as_index=False)
        .agg(
            clim_min_temp_1991_2020=("temperature_2m_min", "mean"),
            clim_max_temp_1991_2020=("temperature_2m_max", "mean"),
        )
    )

    annual_tn = (
        daily_long[daily_long["month"].isin([6, 7, 8, 9])]
        .groupby("year", as_index=False)["is_tropical_daily_proxy"]
        .sum()
        .rename(columns={"is_tropical_daily_proxy": "annual_tn_proxy"})
        .sort_values("year")
    )
    annual_tn["prior_3yr_tn_mean"] = (
        annual_tn["annual_tn_proxy"].shift(1).rolling(window=3, min_periods=1).mean()
    )
    annual_tn["prior_5yr_tn_mean"] = (
        annual_tn["annual_tn_proxy"].shift(1).rolling(window=5, min_periods=1).mean()
    )

    panel = (
        summer_weather.merge(baseline_1991_2020, on="day_of_year", how="left")
        .merge(annual_tn[["year", "prior_3yr_tn_mean", "prior_5yr_tn_mean"]], on="year", how="left")
        .merge(wiki_df, on="date", how="left")
        .merge(news_df, on="date", how="left")
        .merge(comm_df, on="date", how="left")
    )

    if naver_df is not None:
        panel = panel.merge(naver_df, on="date", how="left")

    # 기사·게시글이 없는 날은 실제 0건이므로 0으로 채움
    for zero_col in [
        "news_tropical_articles",
        "news_unique_outlets",
        "community_posts",
        "community_engagement",
    ]:
        if zero_col in panel.columns:
            panel[zero_col] = pd.to_numeric(panel[zero_col], errors="coerce").fillna(0.0).astype(float)

    for wcol in ["wiki_views_tropical_night", "wiki_views_heatwave", "wiki_views_heatstroke", "wiki_views_ac"]:
        if wcol in panel.columns:
            panel[wcol] = pd.to_numeric(panel[wcol], errors="coerce").fillna(0.0).astype(float)

    # 파생 변수
    panel["night_temp_anomaly"] = panel["night_min_temp"] - panel["clim_min_temp_1991_2020"]
    panel["day_of_week"] = panel["date"].dt.day_of_week
    panel["is_weekend"] = panel["day_of_week"].isin([5, 6]).astype(int)
    panel["year_index"] = panel["year"] - START_YEAR_PANEL

    # 로그 변환 관심도 지표
    panel["log_wiki_tropical"] = np.log1p(panel["wiki_views_tropical_night"])
    panel["log_news_tropical"] = np.log1p(panel["news_tropical_articles"])
    panel["log_community_posts"] = np.log1p(panel["community_posts"])

    panel = panel.sort_values("date").reset_index(drop=True)
    master_path = DATA_DIR / "seoul_summer_panel.csv"
    panel.to_csv(master_path, index=False, encoding="utf-8-sig")
    print(f"\n[완료] 통합 분석 패널 저장: {master_path} ({len(panel):,}행 x {panel.shape[1]}열)")
    print(
        f"   - 위키백과 '열대야' 총 조회수: {int(panel['wiki_views_tropical_night'].sum()):,}회\n"
        f"   - 한국어 뉴스 '서울 열대야' 총 기사 수: {int(panel['news_tropical_articles'].sum()):,}건\n"
        f"   - 온라인 커뮤니티 기온·더위 총 게시글 수: {int(panel['community_posts'].sum()):,}건"
    )
    return panel


if __name__ == "__main__":
    build_master_panel()
