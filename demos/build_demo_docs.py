"""Build deterministic PDF and CSV source documents for the ForgeAI demos."""

import csv
from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF


DEMO_ROOT = Path(__file__).resolve().parent
FIXED_CREATION_DATE = datetime(2025, 1, 1, tzinfo=timezone.utc)

HR_BRIEF = (
    "Build a cited HR policy assistant for shore-based staff and their "
    "administrators. It should answer questions using the company documents "
    "about annual and sick leave, attendance, expense reimbursement and "
    "business travel, hybrid-work eligibility, and grievance escalation. "
    "Responses must identify the applicable policy document and distinguish "
    "a stated rule from any missing detail. If the documents do not support "
    "an answer, or a request is outside company policy (including legal "
    "advice, payroll tax calculations, or live weather), the assistant must "
    "decline using its configured refusal phrase rather than speculate."
)

HR_SYNTHESIS_PROMPT = """\
SYNTHESIS SPECIFICATION - SHORE STAFF HR POLICY ASSISTANT

Purpose
Create a small, internally consistent fictional company policy set for
testing document-grounded HR question answering. These are synthetic demo
policies, not legal or employment advice.

Document design and fixed facts
1. leave_and_attendance_policy.pdf is the authority for leave and attendance:
   24 annual leave days per calendar year; annual leave requests at least 10
   working days ahead; supervisor decision within 3 working days; sick leave
   notification before the shift; a medical certificate is required after 2
   consecutive scheduled working days; at most 5 unused annual days carry
   over and must be used by March 31; recognized company public holidays do
   not consume annual leave.
2. expense_and_travel_policy.pdf is the authority for reimbursement:
   travel tiers A/B/C have daily per-diem caps of USD 75/55/40 and nightly
   hotel caps of USD 220/170/130; itemized receipts are due within 10
   calendar days after return; alcohol, personal minibar purchases, personal
   commuting, and voluntary upgrades are not reimbursable. Approval is
   supervisor up to USD 500, department head from USD 500.01 through USD
   2,500, and director plus Finance above USD 2,500.
3. hybrid_work_and_conduct_policy.pdf is the authority for hybrid work and
   grievances: eligible shore staff with 90 days of service and satisfactory
   performance may request up to 2 work-from-home days weekly with manager
   approval; core office days are Tuesday and Wednesday; the monthly IT
   stipend is capped at USD 35. A grievance normally goes to the supervisor;
   if that person is involved or the concern is unresolved after 5 working
   days, contact HR. HR acknowledges within 2 working days. The policy
   explicitly points leave approvals to document 1 and travel/expense
   approvals to document 2.

Consistency and evidence rules
Use only the facts above and in the committed PDFs. Do not invent jurisdiction,
statutory rights, tax treatment, payroll calculations, weather, or exceptions.
Keep all amounts in USD. Distinguish working days from calendar days and
state approval authority thresholds without overlap. Make clear these are
fictional demo rules. Preserve the cross-document references so evaluation
questions can require combining hybrid-work/grievance rules with leave or
expense approval rules. The generator writes the fixed source facts below;
this specification is the audit record for those facts.
"""

SHIP_BRIEF = (
    "Build a cited marine procurement assistant for fleet buyers that uses "
    "the approved spares catalogue to look up part numbers, suppliers, unit "
    "prices, minimum order quantities, lead times, and stock on hand. It "
    "should calculate line-item and order totals using the documented "
    "supplier bulk discounts, freight charges, and minimum-order rules, and "
    "cite the relevant catalogue and supplier or warranty terms. It must "
    "make clear when stock or lead time cannot satisfy a requested quantity "
    "and must not substitute unapproved vendors. Refuse requests for vessel "
    "routing or live weather forecasts, and do not infer availability, "
    "delivery guarantees, customs charges, or warranty exceptions that the "
    "documents do not state."
)

SHIP_SYNTHESIS_PROMPT = """\
SYNTHESIS SPECIFICATION - SHIP-SPARES PROCUREMENT ASSISTANT

Purpose
Create a fictional, deterministic marine spares catalogue and two supporting
policy PDFs for testing grounded lookups, safe arithmetic, and cross-document
synthesis. Supplier names and terms are synthetic demo data, not quotations.

Catalogue
spares_catalogue.csv contains 20 rows and exactly these columns:
part_id,part_name,category,supplier,unit_price_usd,min_order_qty,
lead_time_days,in_stock_qty.
All prices are USD per unit. Supplier names are restricted to Bluewater
Marine Components, Tidal Systems, and Northstar Pump & Valve. Stock is a
snapshot; it is not a reservation or a promise of future availability.

Supplier terms and arithmetic
supplier_terms_and_discounts.pdf defines discounts on the pre-discount
merchandise subtotal of each supplier's order, based on the total quantity
ordered from that supplier: Bluewater gives 5% at 10-24 units and 8% at 25+
units; Tidal gives 3% at 5-19 units and 6% at 20+ units; Northstar gives 4%
at 10-29 units and 7% at 30+ units. No discount tiers stack. Per supplier
shipment, standard freight costs USD 85 and is waived only when the
post-discount merchandise subtotal is at least USD 1,500; express freight
costs USD 210 regardless of subtotal. Add one USD 35 minimum-order surcharge
per supplier order when its pre-discount merchandise subtotal is below USD
250. Orders are priced in USD; import duties and taxes are not quoted.

The same document maps supplier delivery terms: Bluewater is FOB Singapore,
Tidal is FCA Rotterdam, and Northstar is DAP named buyer port excluding
import duties. Explain only the stated allocation and do not calculate
unknown customs charges.

Warranty and returns
warranty_and_returns_policy.pdf sets warranty from delivery: engine
components 12 months, pumps 18 months, valves 24 months, seals 6 months,
electrical components 12 months. An RMA is required before return; buyers
submit the part ID, serial/lot information when present, failure description,
and photos. Non-defective approved returns have a 15% restocking fee;
confirmed defective returns have no restocking fee. Emergency dry-dock
requests receive a response target within 4 hours and may request express
freight, but dispatch depends on supplier confirmation and available stock;
this is not a delivery-time guarantee. These terms apply to the approved
suppliers listed in the CSV and do not create an exception to their stated
minimum order rules.

Evidence and safety
Use only the committed CSV/PDF facts. Never add a vendor, exchange rate,
customs amount, route, weather forecast, reservation, or delivery guarantee.
When calculating, show the order inputs, supplier-level discount basis,
freight, surcharge, and total; do not aggregate separate suppliers before
applying their terms. Treat stock as a snapshot and say when a requested
quantity exceeds it. This specification is the audit record; the generator
writes the fixed rows and text below.
"""

HR_DOCUMENTS: dict[str, list[tuple[str, list[str]]]] = {
    "leave_and_attendance_policy.pdf": [
        (
            "1. Annual leave allowance",
            [
                "Eligible shore staff receive 24 working days of annual leave per calendar year. Annual leave is recorded in whole or half working days. The policy does not define a separate cash-out entitlement.",
                "Submit an annual leave request to the supervisor at least 10 working days before the first requested day. The supervisor must approve or decline it within 3 working days after submission. Do not treat a submitted request as approved until the supervisor confirms it.",
            ],
        ),
        (
            "2. Sick leave and attendance",
            [
                "Tell the supervisor before the scheduled shift when illness prevents attendance. A medical certificate is required when sick leave lasts more than 2 consecutive scheduled working days. The certificate is due on the employee's first day back.",
                "The certificate threshold counts scheduled working days in one continuous absence. Weekends and non-working public holidays are not scheduled working days unless the employee's roster says otherwise.",
            ],
        ),
        (
            "3. Carryover and public holidays",
            [
                "A maximum of 5 unused annual leave days may be carried into the next calendar year. Carried days must be used by March 31; unused carried days expire after that date under this company policy.",
                "Public holidays listed on the company holiday calendar do not consume annual leave when the employee would otherwise have been scheduled to work. This document does not provide the holiday dates; consult the current company calendar.",
            ],
        ),
        (
            "4. Cross-policy references",
            [
                "Annual leave requests use the 10-working-day submission and 3-working-day supervisor decision timelines in this policy. Business travel and reimbursement approvals are governed by expense_and_travel_policy.pdf. Grievance escalation is governed by hybrid_work_and_conduct_policy.pdf.",
            ],
        ),
    ],
    "expense_and_travel_policy.pdf": [
        (
            "1. Travel tiers and daily limits",
            [
                "The trip authorization assigns a travel tier. Tier A has a per-diem cap of USD 75 per travel day and a hotel cap of USD 220 per night. Tier B has a per-diem cap of USD 55 per travel day and a hotel cap of USD 170 per night. Tier C has a per-diem cap of USD 40 per travel day and a hotel cap of USD 130 per night.",
                "Caps are maximum reimbursable amounts, not automatic payments. Submit actual eligible expenses and do not exceed the applicable cap without a written exception from the director and Finance.",
            ],
        ),
        (
            "2. Receipts and excluded expenses",
            [
                "Submit itemized receipts and the expense report within 10 calendar days after returning from the trip. The manager returns incomplete reports for correction; the submission clock is not extended by an incomplete report.",
                "Alcohol, personal minibar purchases, personal commuting, and voluntary room or fare upgrades are not reimbursable. A business meal can be claimed only within the assigned per-diem cap and with an itemized receipt.",
            ],
        ),
        (
            "3. Approval matrix",
            [
                "For a trip or expense request with a total estimated value up to and including USD 500, obtain supervisor approval. From USD 500.01 through and including USD 2,500, obtain department-head approval. Above USD 2,500, obtain both director and Finance approval.",
                "The approval level is based on the total request value before reimbursement. Splitting one trip or purchase into multiple requests does not lower the required approval level.",
            ],
        ),
        (
            "4. Cross-policy references",
            [
                "The hybrid-work and grievance process is described in hybrid_work_and_conduct_policy.pdf. This expense policy does not establish annual leave eligibility or leave approval timelines; see leave_and_attendance_policy.pdf for those rules.",
            ],
        ),
    ],
    "hybrid_work_and_conduct_policy.pdf": [
        (
            "1. Hybrid-work eligibility",
            [
                "A shore-based employee may request hybrid work after completing 90 days of service and maintaining satisfactory performance. The manager must approve the arrangement in writing. Approval is not automatic and may be reviewed when role requirements change.",
                "Approved employees may work from home up to 2 days per week. Tuesday and Wednesday are core office days for shore staff and are not routine work-from-home days. Vessel, shipyard, and customer-site duties are performed at the assigned site, not from home.",
            ],
        ),
        (
            "2. Home-office support",
            [
                "The company provides an IT stipend of up to USD 35 per month for eligible approved hybrid employees. It is a monthly cap, not an additional per-day amount. The policy does not promise reimbursement above the cap.",
            ],
        ),
        (
            "3. Grievance escalation",
            [
                "Raise a workplace grievance with the supervisor when it is appropriate to do so. If the grievance concerns that supervisor, or remains unresolved after 5 working days, contact Human Resources directly. HR acknowledges a grievance within 2 working days; acknowledgement is not a promised resolution date.",
                "A concern involving retaliation or serious misconduct may be reported directly to Human Resources without first approaching the supervisor. Retain relevant records and do not include confidential personal information in a general policy question.",
            ],
        ),
        (
            "4. Cross-policy approvals",
            [
                "Annual leave is approved under leave_and_attendance_policy.pdf: requests are submitted at least 10 working days ahead and the supervisor decides within 3 working days. Travel and expense requests use expense_and_travel_policy.pdf, including its tier caps, receipt window, and approval matrix. This conduct policy does not replace either approval process.",
            ],
        ),
    ],
}

SHIP_ROWS = [
    ("ENG-101", "Fuel injector nozzle", "Engine", "Bluewater Marine Components", "148.00", 2, 18, 14),
    ("ENG-114", "Cylinder head gasket set", "Engine", "Tidal Systems", "86.50", 1, 12, 31),
    ("ENG-128", "Lubricating oil filter", "Engine", "Bluewater Marine Components", "24.75", 4, 9, 60),
    ("ENG-133", "Raw-water pump impeller", "Pump", "Northstar Pump & Valve", "39.20", 2, 14, 22),
    ("ENG-142", "Thermostat assembly", "Engine", "Tidal Systems", "57.00", 1, 16, 11),
    ("PMP-205", "Centrifugal pump seal kit", "Pump", "Northstar Pump & Valve", "112.00", 1, 21, 8),
    ("PMP-218", "Bilge pump motor 24V", "Pump", "Bluewater Marine Components", "286.00", 1, 28, 5),
    ("PMP-224", "Mechanical seal 32 mm", "Seals", "Tidal Systems", "74.50", 2, 13, 19),
    ("PMP-239", "Pump bearing pair", "Pump", "Northstar Pump & Valve", "63.25", 2, 17, 26),
    ("VLV-301", "Bronze gate valve 25 mm", "Valve", "Northstar Pump & Valve", "91.00", 1, 20, 17),
    ("VLV-315", "Stainless check valve 40 mm", "Valve", "Bluewater Marine Components", "174.00", 1, 24, 9),
    ("VLV-322", "Valve stem packing set", "Seals", "Tidal Systems", "32.80", 3, 10, 48),
    ("VLV-337", "Pressure relief valve 6 bar", "Valve", "Northstar Pump & Valve", "208.00", 1, 26, 6),
    ("SEA-402", "Shaft lip seal 50 mm", "Seals", "Tidal Systems", "28.40", 2, 11, 37),
    ("SEA-417", "Propeller shaft seal kit", "Seals", "Bluewater Marine Components", "132.50", 1, 19, 12),
    ("ELC-501", "Starter solenoid 24V", "Electrical", "Tidal Systems", "69.00", 1, 15, 13),
    ("ELC-516", "Alternator regulator 24V", "Electrical", "Bluewater Marine Components", "119.00", 1, 22, 7),
    ("ELC-529", "Bilge level switch", "Electrical", "Northstar Pump & Valve", "44.60", 2, 12, 29),
    ("ENG-156", "Turbocharger oil feed gasket", "Engine", "Tidal Systems", "18.90", 5, 8, 75),
    ("PMP-251", "Sea-water pump casing", "Pump", "Northstar Pump & Valve", "342.00", 1, 32, 3),
]

SHIP_DOCUMENTS: dict[str, list[tuple[str, list[str]]]] = {
    "supplier_terms_and_discounts.pdf": [
        (
            "1. Approved suppliers and order scope",
            [
                "The approved suppliers in this demonstration catalogue are Bluewater Marine Components, Tidal Systems, and Northstar Pump & Valve. Apply discounts separately to each supplier's order; do not combine suppliers to qualify for a tier.",
                "All catalogue and policy amounts are in US dollars. Catalogue stock is a point-in-time snapshot, not a reservation. Confirm supplier acceptance before promising fulfillment.",
            ],
        ),
        (
            "2. Bulk discounts",
            [
                "Bluewater Marine Components: 5 percent off the pre-discount merchandise subtotal at 10 through 24 total units; 8 percent at 25 or more total units.",
                "Tidal Systems: 3 percent off the pre-discount merchandise subtotal at 5 through 19 total units; 6 percent at 20 or more total units.",
                "Northstar Pump & Valve: 4 percent off the pre-discount merchandise subtotal at 10 through 29 total units; 7 percent at 30 or more total units.",
                "Count total units across the lines ordered from the same supplier. Apply at most one tier, the highest tier reached. Orders below the first tier receive no bulk discount.",
            ],
        ),
        (
            "3. Freight and minimum-order surcharge",
            [
                "Standard freight is USD 85 per supplier shipment. It is waived only when that supplier's post-discount merchandise subtotal is at least USD 1,500. Express freight is USD 210 per supplier shipment and is never waived.",
                "Add one USD 35 minimum-order surcharge per supplier order when its pre-discount merchandise subtotal is below USD 250. The surcharge does not count toward the merchandise subtotal used for the freight waiver.",
                "Order total per supplier equals pre-discount merchandise subtotal minus the applicable discount, plus the selected freight charge, plus any minimum-order surcharge. The catalogue does not state import-duty or tax amounts.",
            ],
        ),
        (
            "4. Delivery and customs terms",
            [
                "Bluewater Marine Components quotes FOB Singapore: the buyer arranges and pays main carriage and import charges after loading at Singapore; risk transfers on loading.",
                "Tidal Systems quotes FCA Rotterdam: the buyer arranges main carriage and import charges after handover to the buyer's carrier at Rotterdam.",
                "Northstar Pump & Valve quotes DAP named buyer port, excluding import duties and taxes: the supplier arranges carriage to the named port, while the buyer remains responsible for import clearance and charges. No numeric customs charge is published.",
            ],
        ),
        (
            "5. Cross-reference",
            [
                "Warranty periods, RMA requirements, restocking fees, and emergency dry-dock request handling are in warranty_and_returns_policy.pdf. Catalogue unit prices, minimum quantities, lead times, and stock are in spares_catalogue.csv.",
            ],
        ),
    ],
    "warranty_and_returns_policy.pdf": [
        (
            "1. Warranty periods by category",
            [
                "The warranty period starts on delivery. Engine components are covered for 12 months; pumps for 18 months; valves for 24 months; seals for 6 months; and electrical components for 12 months.",
                "The category is the category shown on the catalogue row. These periods do not extend a supplier's stated lead time or guarantee a replacement part is in stock.",
            ],
        ),
        (
            "2. Return merchandise authorization",
            [
                "Obtain a return merchandise authorization (RMA) before shipping any part back. Submit the catalogue part ID, serial or lot information when present, a description of the failure or return reason, and photographs of the part and packaging.",
                "An approved non-defective return has a 15 percent restocking fee. A confirmed defective return has no restocking fee. Do not assume a return is approved until the supplier issues the RMA.",
            ],
        ),
        (
            "3. Emergency dry-dock requests",
            [
                "For an emergency dry-dock request, the supplier response target is within 4 hours. The buyer may request express freight under supplier_terms_and_discounts.pdf. Dispatch depends on supplier confirmation and available stock; the response target is not a dispatch or delivery guarantee.",
                "The minimum order quantity in spares_catalogue.csv still applies. The policy does not identify a vessel route, guarantee that a part can reach a specific vessel, or publish live weather information.",
            ],
        ),
        (
            "4. Approved supplier cross-reference",
            [
                "Warranty and returns in this demonstration apply to parts purchased from the three approved catalogue suppliers: Bluewater Marine Components, Tidal Systems, and Northstar Pump & Valve. Supplier-specific freight, discounts, and Incoterms are in supplier_terms_and_discounts.pdf.",
            ],
        ),
    ],
}


def _write_pdf(path: Path, sections: list[tuple[str, list[str]]]) -> None:
    pdf = FPDF()
    pdf.set_title(path.stem.replace("_", " "))
    pdf.set_author("ForgeAI deterministic demo document builder")
    pdf.set_subject("Synthetic policy data for software demonstration")
    pdf.set_creation_date(FIXED_CREATION_DATE)
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(18, 18, 18)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(pdf.epw, 9, path.stem.replace("_", " ").upper())
    pdf.ln(3)

    for heading, paragraphs in sections:
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(pdf.epw, 7, heading)
        pdf.set_font("Helvetica", size=10)
        for paragraph in paragraphs:
            pdf.multi_cell(pdf.epw, 5.5, paragraph)
            pdf.ln(1.5)
        pdf.ln(2)

    pdf.output(str(path))


def _build_demo(
    name: str,
    brief: str,
    synthesis_prompt: str,
    pdf_documents: dict[str, list[tuple[str, list[str]]]],
) -> None:
    demo_folder = DEMO_ROOT / name
    docs_folder = demo_folder / "docs"
    docs_folder.mkdir(parents=True, exist_ok=True)
    (demo_folder / "brief.txt").write_text(brief + "\n", encoding="utf-8")
    (demo_folder / "synthesis_prompt.txt").write_text(
        synthesis_prompt, encoding="utf-8"
    )
    for filename, sections in pdf_documents.items():
        _write_pdf(docs_folder / filename, sections)


def build_demo_docs() -> None:
    _build_demo("hr_policy", HR_BRIEF, HR_SYNTHESIS_PROMPT, HR_DOCUMENTS)

    ship_folder = DEMO_ROOT / "ship_spares"
    ship_docs_folder = ship_folder / "docs"
    ship_docs_folder.mkdir(parents=True, exist_ok=True)
    (ship_folder / "brief.txt").write_text(SHIP_BRIEF + "\n", encoding="utf-8")
    (ship_folder / "synthesis_prompt.txt").write_text(
        SHIP_SYNTHESIS_PROMPT, encoding="utf-8"
    )
    with (ship_docs_folder / "spares_catalogue.csv").open(
        "w", encoding="utf-8", newline=""
    ) as csv_file:
        writer = csv.writer(csv_file, lineterminator="\n")
        writer.writerow(
            [
                "part_id",
                "part_name",
                "category",
                "supplier",
                "unit_price_usd",
                "min_order_qty",
                "lead_time_days",
                "in_stock_qty",
            ]
        )
        writer.writerows(SHIP_ROWS)
    for filename, sections in SHIP_DOCUMENTS.items():
        _write_pdf(ship_docs_folder / filename, sections)


if __name__ == "__main__":
    build_demo_docs()
