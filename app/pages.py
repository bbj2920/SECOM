"""HTML dashboard pages. Each page is a thin shell that calls the JSON API."""
from flask import Blueprint, redirect, render_template

bp = Blueprint("pages", __name__)


@bp.get("/")
def overview():
    return render_template("overview.html", active="overview")


@bp.get("/cleaning")
def cleaning():
    return render_template("cleaning.html", active="cleaning")


@bp.get("/quality")
def quality():
    return redirect("/cleaning", code=301)     # old name of the Data cleaning page


@bp.get("/eda")
def eda():
    return render_template("eda.html", active="eda")


@bp.get("/models")
def models():
    return render_template("models.html", active="models")
