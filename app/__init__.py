from dotenv import load_dotenv
from flask import Flask

load_dotenv()

from app.auth import auth_bp
from app.config import Config

Config.validate()

app = Flask(__name__)
app.config.from_object(Config)
app.register_blueprint(auth_bp)
