# Semio2Brain v1.2.3

Downloaded 2026-12-12.

- Zip: `data/semio2brain/Semio2Brain-Database-v1.2.3.zip` (620,468 bytes)
- Source URL: https://zenodo.org/records/4606589/files/thenineteen/Semio2Brain-Database-v1.2.3.zip
- Zenodo concept DOI (from the README badge): https://doi.org/10.5281/zenodo.4473240
- Unzipped workbook: `data/semio2brain/thenineteen-Semio2Brain-Database-fad76bb/Semio2Brain Database.xlsx` (734,322 bytes)
- License file inside the zip: `data/semio2brain/thenineteen-Semio2Brain-Database-fad76bb/LICENSE`
- GitHub: https://github.com/thenineteen/Semio2Brain-Database

## License

MIT. The GitHub repository LICENSE (https://github.com/thenineteen/Semio2Brain-Database/blob/main/LICENSE) and the LICENSE file inside the zip are the same MIT text, copyright (c) 2021 thenineteen. Training allowed: yes.

## Article column

No column is named `article-id`, `article_id`, or `Article ID`.

The article field is column A, header `Reference` (row 2). It holds a bibliographic citation, not a numeric id. It is filled on 309 data rows, and those 309 values are unique. The README says the workbook covers 309 included articles. Later rows for the same article leave `Reference` blank.

## Row count

Sheet `Main` (the data table):

- Row 1 is a group-header row, not field names. Nonempty labels: 'Semiology', 'Ground truth (1/0)', 'Lateralisation', 'Frontal Lobe', 'Occipital Lobe', 'Insula'.
- Row 2 is the field-name row: 129 named columns and 14 empty header cells.
- Rows after the field-name row: 2898. Nonempty data rows: 2573. Entirely empty rows in that range: 325.
- Rows with a `Reference` citation: 309. Unique citations: 309.

Other sheets in the workbook (not the article table): 'Progress', 'semiology_list', 'ali Qs', 'Full GIF Map for Review ', 'GIF list', 'GIF Spare', 'GIF TL', 'GIF FL', 'GIF PL', 'GIF OL', 'GIF CING', 'GIF INSULA', 'GIF HYPOTHALAMUS', 'GIF CEREBELLUM', 'GIF MIXED'.

## Column names

Actual row-2 headers, in column order. Line breaks inside a header are kept as `\n`. Non-breaking spaces were turned into ordinary spaces.

```
A	Reference
B	Relevant Tot Sample
C	Tot Pt included
D	Reported Semiology
E	Semiology Category
F	Ground truth description
G	Post-op Sz Freedom (Engel Ia, Ib; ILAE 1, 2)
H	Concordant Neurophys & Imaging (MRI, PET, SPECT)
I	sEEG (y) and/or ES (ES)
J	Lateralising
K	CL
L	IL
M	BL (Non-lateralising)
N	DomH
O	NonDomH
P	Localising
Q	Reported Localisation
R	TL
S	Anterior (temporal pole)
T	Lateral Temporal
U	STG (includes Transverse Temporal Gyrus, Both Planum)
V	Transverse Temporal Gyrus (Heschl's, BA 41,  42, ?opercula)
W	Planum Temporale
X	Planum Polare
Y	MTG
Z	ITG
AA	Mesial Temporal
AB	Ant Mesial Temporal
AC	Post Mesial Temporal
AD	Enthorinal Cortex
AE	Fusiform
AF	AMYGD
AG	PARAHIPPOCAMPUS
AH	HIPPOCAMPUS
AI	Posterior Temporal
AJ	Basal (including Fusiform OTMG)
AK	OTMG (fusiform)
AL	FL
AM	frontal pole
AN	Pre-frontal (BA 8, 9, 10, 11, 12, 13, 14, 24, 25, 32, 44, 45, 46, 47)
AO	DL-PFC (BA 46) (include subgroups BA 9, 8, 10 - frontopolar/anterior prefrontal)
AP	gyrus rectus (basal = gyrus rectus and OFC)
AQ	Orbito-frontal (BA 10, 11, 12/47) (basal = gyrus rectus and OFC)
AR	Ant OF
AS	Post OF
AT	Lat OF
AU	Med OF
AV	Medial Frontal (include medial premotor and its constituents as its subsets)
AW	Primary Motor Cortex (Pre-central gyrus, BA 4, Rolandic)
AX	medial precentral
AY	Rolandic Operculum (low BA4)
AZ	SFG (F1)
BA	Med SFG
BB	Post SFG
BC	Ant SFG
BD	MFG (F2)
BE	Ant MFG
BF	Mid MFG
BG	Post MFG
BH	IFG (F3)\n(BA 44,45,47)
BI	Pars orbitalis (subgroup of IFG)\n(BA 47)
BJ	Pars Triangularis (subgroup IFG)
BK	Pars opercularis (BA 44)(subgroup IFG, ?opercula)
BL	Premotor frontal (posterior frontal)
BM	Ant Premotor (BA 8, frontal-eye-fields)
BN	Lateral Premotor\n(BA 6)
BO	Ventro-lateral premotor
BP	Dorso-lateral premotor
BQ	Medial Premotor (including pre SMA)
BR	SMA (pre-central gyrus; posterior SFG, MFG)
BS	SSMA
BT	CING
BU	Cingulum (WM)
BV	Ant Cing (frontal, genu)
BW	Ventr Ant Cing\n(BA 24)
BX	Dorsal Ant Cing (BA 32)
BY	Middle Cingulate
BZ	Post Cing
CA	Isthmus
CB	PL
CC	Primary Sensory Cortex (post-central gyrus)
CD	medial anterior parietal
CE	Sup. pariet. lobule
CF	Precuneus (medial post sup parietal lobule)
CG	Inferior Parietal Lobule
CH	Supramarg gyrus (post part of parietal operculum)
CI	Angular gyrus (BA 39)
CJ	parietal operculum (ceiling of secondary somatosensory cortex)
CK	OL
CL	Mesial Occipital
CM	Lingual gyrus  (medial and basal)
CN	Cuneus
CO	Calcarine Cortex
CP	Lateral Occipital (SOG, IOG, LOG)
CQ	Posterior Occipital Gyrus
CR	Superior Occipital Gyrus
CS	Middle Occipital Gyrus
CT	Inferior Occipital Gyrus
CU	INSULA
CV	Ant Ins
CW	Anterior Short Gyrus
CX	Middle Short Gyrus
CY	Post short gyrus
CZ	Precentral gyrus
DA	Postcentral gyrus
DB	Posterior long gyrus
DC	Insular pole
DD	Hypothalamus
DE	Sub-Callosal Cortex
DF	Cerebellum
DG	Hemisphere
DH	Vermis
DI	FT
DJ	TO
DK	TP
DL	FTP
DM	TPO Junction
DN	PO
DO	FP
DP	Perisylvian
DQ	paper including paediatric  age group (0-17) or individual data from pt 0-17
DR	paediatric subgroup <7 years (0-6 yrs) y/n
DS	# tot pt in the paper
DT	# pt excluded
DU	# pt sz free post-surg
DV	Cortical Stimulation (CS)
DW	Spontaneous Semiology (SS)
DX	Epilepsy Topology (ET)
DY	Other factors (e.g. Abs, genetic mutations)
```

Empty header cells on row 2: DZ (column 130), EA (column 131), EB (column 132), EC (column 133), ED (column 134), EE (column 135), EF (column 136), EG (column 137), EH (column 138), EI (column 139), EJ (column 140), EK (column 141), EL (column 142), EM (column 143).

