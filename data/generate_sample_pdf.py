from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

def create_sample_pdf():
    pdf_path = "data/sample_bank_statement.pdf"
    c = canvas.Canvas(pdf_path, pagesize=A4)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 800, "Apex Retail Pvt. Ltd. - Digital Financial Statement")

    c.setFont("Helvetica", 10)
    rows = [
        "2025-01-05  Client Invoice #101 Sales Revenue  85,000.00",
        "2025-01-10  Office Rent Payment  25,000.00",
        "2025-01-18  Monthly Salaries Expense  60,000.00",
        "2025-02-04  Consulting Services Income  110,000.00",
        "2025-02-12  Cloud Hosting Vendor Bill  12,500.00",
        "2025-02-20  Product Sales Deposit  95,000.00",
        "2025-03-03  Subscription Revenue Credit  78,000.00",
        "2025-03-11  Marketing Campaign Expense  18,000.00",
        "2025-03-22  Urgent Bulk Equipment Charge  145,000.00",
        "2025-04-06  Client Invoice #204 Sales  130,000.00",
        "2025-04-15  Utilities and Electricity  8,500.00",
        "2025-04-25  Travel and Operations  14,000.00",
    ]

    y = 760
    for line in rows:
        c.drawString(50, y, line)
        y -= 22

    c.save()
    print(f"Created digital sample PDF at: {pdf_path}")

if __name__ == "__main__":
    create_sample_pdf()