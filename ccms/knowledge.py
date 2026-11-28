"""Domain knowledge: how to recognise a respondent and which department owns it.

Rules are deliberately readable so a CCMS officer can audit and extend them.
Each rule: (regex, party, department-or-None, weight). Weight says how strongly the
respondent points to that department (1.0 = names the department outright,
0.4 = office that serves many departments, e.g. District Collector).
"""
import csv
import os
import re
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(__file__)


def load_departments() -> List[str]:
    with open(os.path.join(HERE, "departments.csv"), newline="") as f:
        return [r["department"] for r in csv.DictReader(f)]


DEPARTMENTS = load_departments()

# Old or informal names seen in labels.csv and in petitions -> current official name.
LEGACY = {
    "Revenue": "Revenue and Disaster Management",
    "Industries": "Industries, Investment Promotion and Commerce",
    "Personnel and Administrative Reforms": "Human Resource Management",
    "Social Welfare and Nutritious Meal Programme": "Social Welfare and Women Empowerment",
    "Labour and Employment": "Labour Welfare and Skill Development",
    "Agriculture": "Agriculture and Farmers Welfare",
    "Backward Classes, Most Backward Classes and Minorities Welfare": "Backward Classes and Minorities Welfare",
    "Environment and Forests": "Environment, Climate Change and Forests",
    "Environment, Climate Change and Forest": "Environment, Climate Change and Forests",
    "Information Technology": "Information Technology and Digital Services",
    "Youth Welfare and Sports": "Youth Welfare and Sports Development",
    "Micro, Small and Medium Enterprises (MSME)": "Micro, Small and Medium Enterprises",
    "MSME": "Micro, Small and Medium Enterprises",
    "Hindu Religious and Charitable Endowments": "Tourism, Culture and Religious Endowments",
    "Tamil Development, Religious Endowments and Information": "Tamil Development and Information",
    "Municipal Administration": "Municipal Administration and Water Supply",
    "Highways": "Highways and Minor Ports",
    "Housing and Urban Development Department": "Housing and Urban Development",
    "Prohibition and Excise": "Home, Prohibition and Excise",
    "Home": "Home, Prohibition and Excise",
    "Commercial Taxes": "Commercial Taxes and Registration",
    "Co-operation": "Co-operation, Food and Consumer Protection",
    "Food and Consumer Protection": "Co-operation, Food and Consumer Protection",
    "Animal Husbandry": "Animal Husbandry, Dairying and Fisheries",
    "Fisheries": "Animal Husbandry, Dairying and Fisheries",
    "Rural Development": "Rural Development and Panchayat Raj",
    "Social Welfare": "Social Welfare and Women Empowerment",
    "Adi Dravidar Welfare": "Adi Dravidar and Tribal Welfare",
    "Labour Welfare": "Labour Welfare and Skill Development",
    "Legislative Assembly": "Legislative Assembly Secretariat",
}


def _key(s: str) -> str:
    s = s.lower().replace("&", " and ")
    s = re.sub(r"\bdept\b\.?", "department", s)
    s = re.sub(r"[^a-z ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_ALIAS: Dict[str, str] = {}
for d in DEPARTMENTS:
    _ALIAS[_key(d)] = d
for old, new in LEGACY.items():
    _ALIAS.setdefault(_key(old), new)
_ALIAS_SORTED = sorted(_ALIAS.items(), key=lambda kv: -len(kv[0]))


def canonical_department(name: Optional[str]) -> Optional[str]:
    """Map any spelling (old name, '&', 'Dept.') to the exact departments.csv name."""
    if not name:
        return None
    k = _key(name)
    if k in _ALIAS:
        return _ALIAS[k]
    return None


def department_named_in(text: str) -> Optional[str]:
    """Find an explicitly named Secretariat department: '..., Energy Department, ...' or
    'Department of Home, Prohibition and Excise'."""
    cands = re.findall(r"([A-Z][A-Za-z,&\-\s]{2,90}?)\s+(?:Department|Dept\.)", text)
    cands += re.findall(r"Department of ([A-Z][A-Za-z,&\-\s]{2,90}?)(?:,|$| Fort| Secretariat)", text)
    for c in cands:
        k = _key(c)
        # longest alias that the candidate ends with ('Government, Energy' -> 'energy')
        for alias, dept in _ALIAS_SORTED:
            if k == alias or k.endswith(" " + alias):
                return dept
    return None


S, C, P = "State", "Central", "Private"

# Bodies whose names sound like Government but are not State bodies (seen mislabelled in labels.csv).
LOOKALIKES = [r"Tamil Nadu Mercantile Bank", r"Tamil Nadu Hotels Association",
              r"Tamil Nadu Cricket Association", r"Central University of Tamil Nadu"]

# Order matters: the first matching rule wins for the party; department votes accumulate.
RULES: List[Tuple[str, str, Optional[str], float]] = [
    # --- look-alikes: 'Tamil Nadu' in the name but NOT a State body -----------------
    (r"Tamil Nadu Mercantile Bank", P, None, 0),
    (r"Tamil Nadu Hotels Association", P, None, 0),
    (r"Tamil Nadu Cricket Association", P, None, 0),
    (r"Central University of Tamil Nadu", C, None, 0),
    # --- unmistakably private firms (before keyword rules like "Textiles") ---------
    (r"\bM/s\.?|Pvt\.? Ltd|Private Limited", P, None, 0),
    # --- Union Government and its bodies ------------------------------------------
    (r"Union of India|Government of India|Ministry of|Rail Bhavan", C, None, 0),
    (r"Southern Railway|Railways?\b(?! Station Road)", C, None, 0),
    (r"Passport", C, None, 0),
    (r"Provident Fund|EPFO|Employees.? State Insurance|\bESIC\b", C, None, 0),
    (r"Life Insurance Corporation|United India Insurance|New India Assurance|National Insurance Co", C, None, 0),
    (r"Indian Oil|Bharat Petroleum|Hindustan Petroleum|\bONGC\b|\bGAIL\b|Neyveli|\bNLC\b", C, None, 0),
    (r"Income[ -]Tax|Central Board of|Customs|Central Excise|Central Goods|\bCGST\b|Directorate of Enforcement", C, None, 0),
    (r"National Highways Authority|\bNHAI\b|Airports Authority|Food Corporation of India", C, None, 0),
    (r"Bharat Sanchar|\bBSNL\b|Postmaster|Department of Posts|India Post", C, None, 0),
    (r"State Bank of India|Indian Bank\b|Canara Bank|Indian Overseas Bank|Bank of Baroda|Punjab National|Union Bank of India|Reserve Bank", C, None, 0),
    (r"Kendriya Vidyalaya|Navodaya|\bCBSE\b|Indian Institute of|National Institute of|\bIIT\b|\bNIT\b|\bAIIMS\b", C, None, 0),
    (r"Central University|Central Government|Cantonment|Indian Army|Indian Navy|Coast Guard|\bCRPF\b|\bCISF\b|Election Commission of India", C, None, 0),
    # --- State Government: named Secretariat department handled separately ------------
    (r"District Collector|The Collector\b", S, "Revenue and Disaster Management", 0.4),
    (r"Tahsildar|Revenue Divisional Officer|Village Administrative Officer|Commissioner of Land|Survey and Settlement", S, "Revenue and Disaster Management", 0.9),
    (r"Sub[- ]Registrar|Registrar of Deeds|Inspector General of Registration|Assistant Commissioner \(ST\)|Commercial Tax|\(CT\)|State Tax Officer", S, "Commercial Taxes and Registration", 0.9),
    (r"Superintendent of Police|Inspector of Police|Commissioner of Police|Director General of Police|Police Station|Prohibition Enforcement|\bTASMAC\b|State Marketing Corporation|Superintendent of Prisons|Fire and Rescue", S, "Home, Prohibition and Excise", 0.9),
    (r"(?<!Transport )(?<!Marketing )(?<!Development )(?<!Insurance )(?<!Oil )Corporation(?! Ltd)(?! of India)|Municipality|Municipal Commissioner|Town Panchayat|TWAD|Water Supply and Drainage Board|Metro Water|Metropolitan Water", S, "Municipal Administration and Water Supply", 0.8),
    (r"Block Development Officer|District Panchayat Officer|Panchayat Union|Village Panchayat|Assistant Director \(Panchayats\)|Rural Development", S, "Rural Development and Panchayat Raj", 0.8),
    (r"Chief Educational Officer|District Educational Officer|Director of School Education|School Education|Director of Public Instruction|\(DPI\)|Elementary Education|Government (?:Higher )?Secondary School|Panchayat Union (?:Primary|Middle) School", S, "School Education", 0.8),
    (r"University|Director of Collegiate Education|Government Arts College|Collegiate Education|Technical Education|Government Polytechnic|Government Engineering College", S, "Higher Education", 0.8),
    (r"Medical College|Joint Director of Health|Deputy Director of Health|Director of Public Health|Medical Services|Government Hospital|Primary Health Centre|Health Services|Medical Education", S, "Health and Family Welfare", 0.8),
    (r"Pollution Control Board|District Forest Officer|Forest|Wildlife Warden|Conservator", S, "Environment, Climate Change and Forests", 0.8),
    (r"\bTNEB\b|TANGEDCO|Electricity|Generation and Distribution Corporation|TANTRANSCO|Electrical Inspector", S, "Energy", 0.9),
    (r"Regional Transport Officer|Transport Commissioner|State Transport Corporation|\bTNSTC\b|\bSETC\b|Metropolitan Transport Corporation", S, "Transport", 0.9),
    (r"HR\s?&\s?CE|Hindu Religious|Arulmigu|Temple|Tourism Development Corporation|Commissioner of Museums|Art and Culture", S, "Tourism, Culture and Religious Endowments", 0.9),
    (r"Registrar of Co-operative|Co-operative Societ|Co-operative Bank|District Supply Officer|Civil Supplies|Consumer Protection|Fair Price|Co-operative Milk", S, "Co-operation, Food and Consumer Protection", 0.8),
    (r"Housing Board|\bCMDA\b|Metropolitan Development Authority|Local Planning Authority|Town and Country Planning|\bDTCP\b|Slum Clearance|Urban Habitat", S, "Housing and Urban Development", 0.9),
    (r"PWD \(Buildings\)|Public Works Department \(Buildings\)|Buildings? (?:Division|Circle)", S, "Public Works", 0.9),
    (r"Water Resources|Executive Engineer, PWD \(WRD\)|Irrigation", S, "Water Resources", 0.9),
    (r"\bSIPCOT\b|\bTIDCO\b|\bTIIC\b|Guidance Tamil Nadu|Industrial Development Corporation", S, "Industries, Investment Promotion and Commerce", 0.9),
    (r"\bAavin\b|Animal Husbandry|Veterinary|Fisheries|Milk Producers", S, "Animal Husbandry, Dairying and Fisheries", 0.9),
    (r"Public Service Commission|\bTNPSC\b|Uniformed Services Recruitment", S, "Human Resource Management", 0.6),
    (r"District Social Welfare Officer|Social Welfare|Noon Meal|Integrated Child Development", S, "Social Welfare and Women Empowerment", 0.9),
    (r"Differently Abled", S, "Welfare of Differently Abled Persons", 0.9),
    (r"Adi Dravidar|Tribal Welfare", S, "Adi Dravidar and Tribal Welfare", 0.9),
    (r"Backward Classes|Minorities Welfare|Most Backward", S, "Backward Classes and Minorities Welfare", 0.9),
    (r"Labour|Inspector of Factories|Employment and Training|Industrial Safety", S, "Labour Welfare and Skill Development", 0.8),
    (r"Agricultur|Horticulture|Agricultural Marketing|Seed Certification", S, "Agriculture and Farmers Welfare", 0.8),
    (r"Highways(?! Authority)|Minor Ports|Maritime Board", S, "Highways and Minor Ports", 0.9),
    (r"Geology and Mining|Mines|Quarry|Natural Resources", S, "Natural Resources", 0.8),
    (r"Handloom|Textiles|Co-optex|Sericulture", S, "Handlooms and Textiles", 0.8),
    (r"Treasuries|Accountant General|Pension Directorate|Commissioner of Treasuries", S, "Finance", 0.6),
    (r"Evaluation and Applied Research|State Planning Commission|Planning and Development", S, "Planning and Development", 0.8),
    (r"Electronics Corporation of Tamil Nadu|\bELCOT\b|e-Governance|Information Technology", S, "Information Technology and Digital Services", 0.8),
    (r"Sports Development Authority|\bSDAT\b|Youth Welfare", S, "Youth Welfare and Sports Development", 0.8),
    (r"Tamil Development|Information and Public Relations|Tamil Virtual Academy", S, "Tamil Development and Information", 0.8),
    (r"Public Prosecutor|Government Pleader|Law Department|Advocate General", S, "Law", 0.6),
    (r"Legislative Assembly", S, "Legislative Assembly Secretariat", 0.9),
    (r"Protocol|Public Department|Freedom Fighter|Ex-Servicemen", S, "Public", 0.7),
    (r"Small Industries|\bMSME\b|Micro, Small", S, "Micro, Small and Medium Enterprises", 0.8),
    # --- generic State signals --------------------------------------------------
    (r"State of Tamil Nadu|Government of Tamil Nadu|Secretary to Government|Fort St\.? George|Secretariat|Tamil Nadu State|Government of T\.?N", S, None, 0),
    (r"^The (?:Executive Engineer|Commissioner|Member Secretary|Special Officer|Executive Officer|Director|Deputy Director|Joint Director|Assistant Director|District [A-Z][a-z]+ Officer)\b", S, None, 0),
    (r"^(?:The )?(?:Government|Tamil Nadu) ", S, None, 0),
    # --- private ------------------------------------------------------------------
    (r"\bM/s\.?|Pvt\.? Ltd|Private Limited|\bLLP\b|Trust\b|Association|Matriculation|Correspondent|Management of|Builders|Agencies|Textiles Pvt|Hospitals? Pvt|Society\b(?! Ltd)|Educational", P, None, 0),
    (r"^(?:Thiru\.|Tmt\.|Selvi\.?|Mr\.|Mrs\.|Ms\.)?\s*(?:[A-Z]\.\s*){1,3}[A-Z][a-z]+(?: [A-Z][a-z]+)?$", P, None, 0),
    (r"^The (?:President|Secretary|Manager|Proprietor|Partner|Chairman|Managing Director)\b", P, None, 0),
    (r"\bLtd\.?|Limited|\bBank\b|Company|Finance\b", P, None, 0),
]

_COMPILED = [(re.compile(rx, re.I if party != P else 0), party, dept, w) for rx, party, dept, w in RULES]


def tag_respondent(text: str) -> Dict:
    """Classify one respondent. Returns party, department votes and the rule that fired."""
    party, rule = None, None
    votes: Dict[str, float] = {}
    named = department_named_in(text)
    for rx, p, dept, w in _COMPILED:
        if rx.search(text):
            if party is None:
                party, rule = p, rx.pattern
            if dept and p == S and (party == S):
                votes[dept] = max(votes.get(dept, 0), w)
    if named:
        if party in (None, S):
            party = S
            rule = rule or "named department"
        if party == S:
            votes[named] = 1.0
    if party != S:
        votes = {}
    known_lookalike = any(re.search(rx, text) for rx in LOOKALIKES)
    return {"text": text, "party": party, "department_votes": votes, "named_department": named,
            "rule": rule, "known_lookalike": known_lookalike}
