-- Every stress-test satellite needs its charge-off history: all six portfolios must be present.
select p.portfolio
from (values ('all_loans'), ('c_and_i'), ('cre'), ('credit_card'), ('other_consumer'),
             ('residential')) as p(portfolio)
left join (select distinct portfolio from {{ ref('charge_off_quarterly') }}) c using (portfolio)
where c.portfolio is null
