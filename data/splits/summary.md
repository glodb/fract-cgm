# Splits summary

Day table: 437732 patient-device-days, 1975 persons.
Counts are patient-device-days (persons in brackets). '' = unused (too few days, buffer day, or other dataset).

## split1_days

| dataset       |   days_test |   days_train |   days_val |   persons_test |   persons_train |   persons_val |
|:--------------|------------:|-------------:|-----------:|---------------:|----------------:|--------------:|
| cgmacros      |          67 |          413 |          2 |             44 |              44 |             1 |
| metabonet     |       85357 |       259625 |      83555 |           1811 |            1813 |          1796 |
| shanghai_t1dm |          18 |           71 |          9 |              8 |               9 |             4 |
| shanghai_t2dm |         126 |          520 |         41 |             70 |              76 |            23 |

## split2_patients_s0

| dataset       |   days_test |   days_train |   days_val |   persons_test |   persons_train |   persons_val |
|:--------------|------------:|-------------:|-----------:|---------------:|----------------:|--------------:|
| cgmacros      |         131 |          565 |        127 |              7 |              31 |             7 |
| metabonet     |       65652 |       303223 |      66792 |            273 |            1272 |           273 |
| shanghai_t1dm |          42 |           90 |         19 |              2 |               8 |             2 |
| shanghai_t2dm |         154 |          725 |        212 |             15 |              70 |            15 |

## split2_patients_s1

| dataset       |   days_test |   days_train |   days_val |   persons_test |   persons_train |   persons_val |
|:--------------|------------:|-------------:|-----------:|---------------:|----------------:|--------------:|
| cgmacros      |         132 |          563 |        128 |              7 |              31 |             7 |
| metabonet     |       64359 |       307981 |      63327 |            273 |            1272 |           273 |
| shanghai_t1dm |          21 |           73 |         57 |              2 |               8 |             2 |
| shanghai_t2dm |         170 |          772 |        149 |             15 |              70 |            15 |

## split2_patients_s2

| dataset       |   days_test |   days_train |   days_val |   persons_test |   persons_train |   persons_val |
|:--------------|------------:|-------------:|-----------:|---------------:|----------------:|--------------:|
| cgmacros      |         130 |          564 |        129 |              7 |              31 |             7 |
| metabonet     |       64173 |       305582 |      65912 |            273 |            1272 |           273 |
| shanghai_t1dm |          27 |          104 |         20 |              2 |               8 |             2 |
| shanghai_t2dm |         167 |          763 |        161 |             15 |              70 |            15 |

## split3_shanghai_t1dm

| dataset       |   days_test |   days_train |   days_val |   persons_test |   persons_train |   persons_val |
|:--------------|------------:|-------------:|-----------:|---------------:|----------------:|--------------:|
| metabonet     |           0 |       367798 |      67869 |              0 |            1532 |           286 |
| shanghai_t1dm |         151 |            0 |          0 |             12 |               0 |             0 |

## split3_shanghai_t2dm

| dataset       |   days_test |   days_train |   days_val |   persons_test |   persons_train |   persons_val |
|:--------------|------------:|-------------:|-----------:|---------------:|----------------:|--------------:|
| metabonet     |           0 |       367798 |      67869 |              0 |            1532 |           286 |
| shanghai_t2dm |        1091 |            0 |          0 |            100 |               0 |             0 |

## split3_cgmacros

| dataset   |   days_test |   days_train |   days_val |   persons_test |   persons_train |   persons_val |
|:----------|------------:|-------------:|-----------:|---------------:|----------------:|--------------:|
| cgmacros  |         823 |            0 |          0 |             45 |               0 |             0 |
| metabonet |           0 |       367798 |      67869 |              0 |            1532 |           286 |

## Slow-poisoning test eligibility (>= 21 kept days)

| dataset       |   persons |   median_days |
|:--------------|----------:|--------------:|
| metabonet     |      1787 |         222   |
| shanghai_t1dm |         2 |          28.5 |
| shanghai_t2dm |         8 |          26   |
