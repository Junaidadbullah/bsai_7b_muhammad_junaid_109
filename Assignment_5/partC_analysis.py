"""Validate new official-prompt responses and reconstruct the five-row course submission CSV.

This script DOES NOT generate, improve, guess or simulate any participant answer.
"""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent

# New official-prompt observations; original earlier experiment archived separately.
def main():
    raw=pd.read_csv(ROOT/'data'/'partC_reader_responses.csv',dtype={'reader_id':str,'map_id':str,'county_code':str})
    assert len(raw)==30, f'Expected 30 selected counties; found {len(raw)}'
    assert set(raw.reader_id)=={'R1','R2','R3','R4','R5'}
    assert set(raw.map_id)=={'A','B'}
    assert set(raw['rank'])=={1,2,3}
    assert raw[['reader_id','map_id','rank']].drop_duplicates().shape[0]==30
    assert raw[['reader_id','map_id','county_code']].drop_duplicates().shape[0]==30
    data=pd.read_csv(ROOT/'data'/'county_crime.csv')
    assert set(raw.county_code).issubset(set(data.code))
    assert (raw.response_source=='user_reported_new_official_prompt').all()
    expected={
      'R1':(['D04','D15','D13'],['D08','D05','D15']),
      'R2':(['D04','D15','D13'],['D08','D13','D15']),
      'R3':(['D04','D15','D13'],['D08','D05','D15']),
      'R4':(['D04','D15','D13'],['D05','D13','D15']),
      'R5':(['D04','D15','D13'],['D08','D15','D13']),
    }
    rows=[]
    for rid,(ea,eb) in expected.items():
        a=raw[(raw.reader_id==rid)&(raw.map_id=='A')].sort_values('rank').county_code.tolist()
        b=raw[(raw.reader_id==rid)&(raw.map_id=='B')].sort_values('rank').county_code.tolist()
        assert (a,b)==(ea,eb),f'Changed responses for {rid}: {a,b}'
        rows.append({'reader':rid,'map_a_top3':', '.join(a),'map_b_top3':', '.join(b),'overlap_count':len(set(a)&set(b))})
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/'partC_reader_results.csv',index=False)
    crime=data.copy();crime['rate']=crime.crimes_reported/crime.population*100000
    tc=crime.nlargest(3,'crimes_reported').code.tolist();tr=crime.nlargest(3,'rate').code.tolist()
    report=(f'Part C — recorded reader-choice study (five supplied response sets)\n'
            f'Number of reported selections: {len(raw)}. Mean set overlap: {out.overlap_count.mean():.2f}/3.\n'
            f'Data top 3, raw count: {tc}. Data top 3, normalized rate: {tr}. Shared top-three codes: {len(set(tc)&set(tr))}.\n'
            f'r(count,population)={crime.crimes_reported.corr(crime.population):.4f}.\n'
            f'Map A is primarily a map of total incident numbers (related to population).\n'
            f'Map B maps reported incident rates per 100,000 residents, not total calls.\n'
            f'The new reported study used the exact police-allocation question and collected reasons for both maps.\n'
            f'Ten reasons for the new round are preserved verbatim in partC_reader_reasons.csv.\n'
            f'Five distinct readers were confirmed by the submitter; independent identity and collection timing are not externally authenticated.\n'
            f'Study is descriptive, not evidence of actual crime risk or where police should be deployed.\n')
    (ROOT/'partC_output.txt').write_text(report,encoding='utf-8')
    print(out.to_string(index=False));print(report)

if __name__=='__main__':main()
