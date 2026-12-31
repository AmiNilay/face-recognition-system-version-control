"""
Attendance analytics route.
Module: src/api/routes_attendance.py
"""

from typing import Optional

from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse, Response

from src import paths
from src.database_manager import DatabaseManager
from src.reporting import AttendanceReporter
from src.api.schemas import AttendanceAttendee, AttendanceSummaryResponse


def register_attendance_routes(app: FastAPI) -> None:
    @app.get("/api/v1/attendance", response_model=AttendanceSummaryResponse, tags=["Attendance"],
             summary="Query Daily Attendance Analytics in IST")
    async def get_attendance_summary(
        date: Optional[str] = Query(None, description="Target date in YYYY-MM-DD format (IST). Defaults to today."),
        format: str = Query("json", pattern="^(json|csv|html)$", description="Format: json, csv, or html")
    ):
        """
        Retrieve daily attendance breakdown including total present, absentees,
        arrival times, and average verification confidences in Indian Standard Time.
        """
        db: DatabaseManager = app.state.db_manager
        if db is None:
            db = DatabaseManager()
            app.state.db_manager = db

        reporter = AttendanceReporter(db)
        summary = reporter.generate_daily_summary(target_date=date)

        if format == "csv":
            csv_path = paths.DATA_DIR / f"attendance_summary_{summary['date']}.csv"
            reporter.export_csv(summary, output_path=str(csv_path))
            if csv_path.exists():
                return Response(
                    content=csv_path.read_text(encoding="utf-8"),
                    media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{csv_path.name}"'}
                )
            raise HTTPException(status_code=500, detail="Failed to generate CSV export.")

        elif format == "html":
            html_content = reporter.export_html(summary)
            return HTMLResponse(content=html_content)

        # Standard JSON response
        attendees = [
            AttendanceAttendee(
                name=a['name'],
                first_seen=a['first_seen'],
                last_seen=a['last_seen'],
                sightings=a['sightings'],
                avg_confidence=a['avg_confidence']
            )
            for a in summary.get('attendees', [])
        ]

        return AttendanceSummaryResponse(
            date=summary['date'],
            generated_at_ist=summary['generated_at'],
            total_enrolled=summary['total_enrolled'],
            total_present=summary['total_present'],
            total_absent=summary['total_absent'],
            attendance_rate=summary['attendance_rate'],
            overall_avg_confidence=summary['overall_avg_confidence'],
            total_sightings=summary['total_sightings'],
            attendees=attendees,
            absentees=summary.get('absentees', [])
        )
