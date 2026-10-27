"""Week 5 optional bonus: independently sourced World Bank country counts / Natural Earth geometries.

Run: python partF_map.py
Requires internet on first run; source data and attribution saved alongside the figure.
"""
from __future__ import annotations
import json
from datetime import date
from pathlib import Path
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.cm import ScalarMappable

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'partF_real_sources'
DATA.mkdir(parents=True, exist_ok=True)
YEAR = 2023
WORLD_BANK = 'https://api.worldbank.org/v2/country/all/indicator/'
BOUNDARY_URL = 'https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson'


def cached_download(url: str, destination: Path) -> Path:
    if not destination.exists():
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        destination.write_bytes(response.content)
    return destination


def wb_indicator(indicator: str) -> pd.DataFrame:
    url = f'{WORLD_BANK}{indicator}?format=json&date={YEAR}&per_page=20000'
    path = cached_download(url, DATA / f'{indicator}_{YEAR}.json')
    metadata, records = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(records, list):
        raise ValueError(f'World Bank returned no rows: {indicator}')
    rows = [{'iso3': item['countryiso3code'], indicator: item['value']}
            for item in records if item.get('countryiso3code') and item.get('value') is not None]
    frame = pd.DataFrame(rows)
    if frame['iso3'].duplicated().any():
        raise ValueError('Duplicate country indicator code')
    return frame


def main():
    urban = wb_indicator('SP.URB.TOTL')  # people living in urban areas: count
    total = wb_indicator('SP.POP.TOTL')  # national population: count
    merged = urban.merge(total, on='iso3', validate='one_to_one')
    merged = merged[merged['SP.POP.TOTL'] > 0].copy()
    merged['urban_pct'] = 100 * merged['SP.URB.TOTL'] / merged['SP.POP.TOTL']
    if not merged['urban_pct'].between(0, 100.0001).all():
        raise ValueError('Some urban shares outside 0–100; inspect input data')

    boundary_file = cached_download(BOUNDARY_URL, DATA / 'natural_earth_110m_countries.geojson')
    geometry = gpd.read_file(boundary_file)
    print('Boundary fields:', list(geometry.columns))
    key = next((c for c in ('ADM0_A3', 'SOV_A3', 'ISO_A3_EH', 'ISO_A3') if c in geometry.columns), None)
    if key is None:
        raise ValueError('No known Natural Earth ISO3 boundary key found')
    # Prefer ADM0_A3, which usually agrees with World Bank ISO3; report unmatched countries.
    geometry['iso3'] = geometry[key].astype(str)
    countries = geometry.merge(merged, on='iso3', how='inner', validate='one_to_one')
    missing_geom = sorted(set(merged.iso3) - set(countries.iso3))
    print(f'World Bank countries with valid counts: {len(merged)}; mapped: {len(countries)}; without geometry: {len(missing_geom)}')
    if len(countries) < 90:
        raise ValueError('Fewer than 90 countries matched: verify Natural Earth ISO join')
    # EPSG:6933 is WGS84 / NSIDC EASE-Grid 2.0 Global, an equal-area CRS.
    countries = countries.to_crs('EPSG:6933')
    valid = countries['urban_pct'].to_numpy(dtype=float)
    bounds = np.quantile(valid, [0, .2, .4, .6, .8, 1.0])
    if len(np.unique(bounds)) != 6:
        raise ValueError('Quantile breaks tied; classification needs review')
    fig, ax = plt.subplots(figsize=(14, 7.2))
    cmap = plt.get_cmap('Blues', 5)
    countries.plot(column='urban_pct', cmap=cmap, ax=ax, legend=False,
                   edgecolor='#555555', linewidth=0.22,
                   norm=BoundaryNorm(bounds, 5, clip=True), missing_kwds={'color': 'lightgrey'})
    ax.set_axis_off()
    ax.set_title(f'Urban population share differs widely across countries ({YEAR})', loc='left', fontsize=17, pad=15)
    scalar = ScalarMappable(norm=BoundaryNorm(bounds, 5, clip=True), cmap=cmap)
    scalar.set_array([])
    cb = fig.colorbar(scalar, ax=ax, orientation='horizontal', fraction=.035, pad=.025,
                      ticks=(bounds[:-1] + bounds[1:])/2)
    cb.ax.set_xticklabels([f'{bounds[i]:.1f}–{bounds[i+1]:.1f}%' for i in range(5)], fontsize=9)
    cb.set_label('Urban population as % of total residents · 5 quantile classes')
    fig.text(.05, .075, 'Rate = World Bank urban population count ÷ World Bank total population × 100. No raw-count geography.', fontsize=9)
    fig.text(.05, .052, 'Data: World Bank indicators SP.URB.TOTL and SP.POP.TOTL, year 2023. Borders: Natural Earth 1:110m admin-0 via nvkelso repository.', fontsize=8)
    fig.text(.05, .029, f'Projection: EPSG:6933 (equal-area). Download recorded in partF_sources.json; matched {len(countries)}, unmatched {len(missing_geom)} country codes.', fontsize=8)
    fig.savefig(ROOT / 'partF_map.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(countries.drop(columns='geometry')).to_csv(ROOT / 'partF_joined_rates.csv', index=False)
    (ROOT / 'partF_sources.json').write_text(json.dumps({
        'download_date': date.today().isoformat(),
        'indicator_year': YEAR,
        'urban_population_url': f'{WORLD_BANK}SP.URB.TOTL?format=json&date={YEAR}&per_page=20000',
        'population_url': f'{WORLD_BANK}SP.POP.TOTL?format=json&date={YEAR}&per_page=20000',
        'boundaries_url': BOUNDARY_URL,
        'boundary_source': 'Natural Earth 1:110m admin-0, nvkelso/natural-earth-vector GitHub repository',
        'projection': 'EPSG:6933 equal-area',
        'classification': 'five quantile classes computed from mapped urban shares',
        'matched_countries': len(countries),
        'unmatched_iso3': missing_geom,
        'raw_count_counterfactual': 'Raw urban-population counts would mainly highlight populous countries, rather than those with the greatest urban share.'
    }, indent=2), encoding='utf-8')
    print('Saved partF_map.png and partF_sources.json. Class boundaries:', bounds)


if __name__ == '__main__':
    main()
