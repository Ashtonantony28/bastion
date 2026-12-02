-- Annualised net charge-off rates (percent of average loans, SA) for all US commercial banks by
-- loan portfolio, one row per quarter and portfolio. Targets of the M8 stress-test satellites.
with m as (
    select series_id, obs_date, value
    from {{ ref('stg_fred_observations') }}
    where series_id in ('CORALACBS', 'CORBLACBS', 'CORCREXFACBS', 'CORCCACBS', 'COROCLACBS',
                        'CORSFRMACBS')
)
select
    last_day(obs_date + interval 2 month) as quarter_end,
    case series_id
        when 'CORALACBS' then 'all_loans'
        when 'CORBLACBS' then 'c_and_i'
        when 'CORCREXFACBS' then 'cre'
        when 'CORCCACBS' then 'credit_card'
        when 'COROCLACBS' then 'other_consumer'
        when 'CORSFRMACBS' then 'residential'
    end as portfolio,
    value as nco_rate_pct
from m
