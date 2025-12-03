import requests
import time
import pandas as pd


ACCESS_TOKEN = "eyJ0eXAiOiJKV1QiLCJhbGciOiJSUzI1NiIsImp0aSI6IjMzM2IyYWNjZmM2NmY3OTFjOTljNTEwNTdjYzNkOWY5ZjQ1YjAyMjZmYzJlNGM0MzczOTIwZmEyZmZlODljMTBmMGRiODg1NmY3MzMwNTAwIn0.eyJhdWQiOiI1MzUzYTU3M2JhZGYyMmZkZWZmM2ZhYTA4NDg3ZDE2MSIsImp0aSI6IjMzM2IyYWNjZmM2NmY3OTFjOTljNTEwNTdjYzNkOWY5ZjQ1YjAyMjZmYzJlNGM0MzczOTIwZmEyZmZlODljMTBmMGRiODg1NmY3MzMwNTAwIiwiaWF0IjoxNzY0NDgwODQxLCJuYmYiOjE3NjQ0ODA4NDEsImV4cCI6MTc2NzA3Mjg0MSwic3ViIjoiMTk1MzUxNDkiLCJzY29wZXMiOltdfQ.N6Rk0INA3aAO_D5ZrFI9J1L4wxQgXo25jZI-QVJL8gObx07YhZ2q_MLhDZ44F_ly0l37dG4c0mhFyfgQIRNJ9cc3JwRRunFKHAgUImbvAdnrrLVbxhKxO2sW3kDfhaqdAxGYmxpN--Khm3qx5aK15G-M7jTPMmn-e7JDA49apoRLjD3COHR16oSAQS4-zaf41AGL2BzLsb9cd9Z4SKFRKGmiv-wtkuTceCbMq2srbQOEzOD5tM8rsXhw_QC_1-sz9EDFklTA2mb_4kjvaacTh_dS-aXWlMBze1ociNExb2TKvNqNwfeJ8WEgYgQcHVuZe_Y5hJLPAeN7hmNtvRSdtw"
HEADERS = {"Authorization": f"Bearer {ACCESS_TOKEN}"}

BASE_URL = "https://api.myanimelist.net/v2/anime/season"

def fetch_season(year, season):
    all_data = []
    offset = 0
    limit = 100

    while True:
        params = {
            "limit": limit,
            "offset": offset,
            "fields": "id,title,synopsis,mean,num_list_users,popularity,genres,media_type,source,rating,studios"
        }

        r = requests.get(
            f"https://api.myanimelist.net/v2/anime/season/{year}/{season}",
            headers=HEADERS,
            params=params
        )

        # CEK STATUS DULU
        if r.status_code != 200:
            print(f"=== !!! === HTTP {r.status_code} at {year}-{season}, offset {offset}")
            time.sleep(8)
            continue

        # PARSE JSON AMAN
        try:
            data = r.json()
        except ValueError:
            print(f"=== !!! === Non-JSON response at {year}-{season}, offset {offset}")
            print(r.text[:200])
            time.sleep(10)
            continue

        if "data" not in data or len(data["data"]) == 0:
            break

        for item in data["data"]:
            node = item["node"]

            synopsis = node.get("synopsis")
            if not synopsis:
                continue

            all_data.append({
                "id": node["id"],
                "title": node["title"],
                "synopsis": synopsis,
                "popularity": node["popularity"],
                "mean": node.get("mean", None),
                "num_list_users": node.get("num_list_users", None),
                "genres": [g["name"] for g in node.get("genres", [])],
                "media_type": node["media_type"],
                "source": node.get("source", None),
                "rating": node.get("rating", None),
                "studios": [g["name"] for g in node.get("studios", [])],
                "year": year,
                "season": season
            })

        offset += limit
        time.sleep(1.2) 

    return pd.DataFrame(all_data)

seasons = ["winter", "spring", "summer", "fall"]
all_df = []

for year in range(2016, 2026): 
    for season in seasons:
        print(f"Fetching {year} {season}...")
        df = fetch_season(year, season)
        df.to_csv(f"data/raw/raw_{year}_{season}.csv", index=False)
        all_df.append(df)

final_df = pd.concat(all_df, ignore_index=True)
final_df.to_csv("data/raw_all_seasons.csv", index=False)

print("All seasonal data saved")