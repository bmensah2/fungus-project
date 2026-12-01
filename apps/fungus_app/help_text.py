"""The help texts of the Fungus App."""
from __future__ import annotations


# ----------------------------------------------------------------------------------------------- Fungus App
GENERAL = """
<h2>Fungus App</h2>
<p>This program measures the fungus area on new pictures with a model you trained in the Fungus Training Studio. You do not
outline anything: choose a model, choose the pictures, press <b>Measure</b>.</p>

<h3>What you get for every picture</h3>
<table cellspacing="0" cellpadding="3">
<tr><td><b>Image Name</b></td><td>the picture (with its subfolder, if it is in one).</td></tr>
<tr><td><b>Total Dish area (mm&sup2;)</b></td><td>the area of the dish: &pi; &times; (inner diameter &divide; 2)&sup2;.</td></tr>
<tr><td><b>Fungus area (mm&sup2;)</b></td><td>the colony the model found, in mm&sup2;, from the dish scale.</td></tr>
<tr><td><b>Fungus %</b></td><td>fungus area &divide; total dish area &times; 100.</td></tr>
</table>
<p>These four numbers are shown on the dish in the image (see <i>Dishes in a picture</i> below), and in one line under the
image. (The panel steps aside while you set the dish circle.) <b>Tools &gt; Formulas</b> lists every calculation with the numbers of the image on
screen filled in. Every measured image is also added to
<b>fungus_area.csv</b> in the Save folder (one row per dish; measuring a picture again replaces its rows), and its overlay picture is saved in the
<b>overlays</b> folder there.</p>

<h3>Dishes in a picture</h3>
<p>When you click a picture the app finds every round dish in it by itself, whether there is one or several (the dishes are
all the size of the calibrated dish and do not touch each other): each gets a <b>number</b> (like reading text: the top row first,
from left to right) and a dashed circle. <b>Measure</b> then measures the colony inside each dish on its own. When there are
<b>several dishes</b>, each gets a panel with its four numbers (Dish, Total Dish area, Fungus area, Fungus %), always on the top left of
its dish and all with the same text size. When there is <b>only one dish</b>, its panel (Image Name, Total Dish area, Fungus area,
Fungus %) is on the top left of the image, as in the first versions of the program. The dish number stays in a small tag at the bottom of each dish, on the screen and burned into the saved
overlay picture, so a measured image can be reviewed later. The same panels and circles are drawn on the saved overlay picture, and <b>fungus_area.csv</b> gets one row per
dish (columns <b>Image Name</b>, <b>Dish #</b>, the areas, <b>Fungus %</b>, the overlay file and the time). The position of each dish, whether it is cut off and the model used are kept in <b>fungus_area_details.json</b> beside the CSV, so the app can draw the dishes again when you open a measured image. If no round dish of the calibrated size is found, the whole picture is measured as one dish and the
status bar says so: calibrate on one of the dishes (Tools &gt; Dish Scale) so the program knows their size. A dish that runs off the edge of the
image is still found (from the part of its rim that is visible) and measured: its panel says <i>cut off</i>, the status bar says
so after Measure (<i>dish cut off</i>, or <i>colony cut off</i> when the colony
itself reaches the edge, then its area is too small). The area of a colony that lies fully in view is still right.
The Formulas window shows the numbers of Dish 1.</p>

<h3>The Model folder</h3>
<p>The Model folder has one subfolder for each trained model, and each subfolder holds that model's <b>.pt</b> file. The
subfolder name is the name shown in the Model drop-down. Models trained with the Fungus Training Studio keep everything they
need inside model.pt, so copying model.pt into a new subfolder is enough. For an older run use <i>export_model.py</i>
(run: export_model.bat "run folder" "Model folder") once.</p>
<p>When the app opens it looks for a folder called <b>trained_model</b> in the project folder (beside fungus_app.py) and
loads the models from it. If there is no such folder, press <i>Browse&hellip;</i> next to <b>Model</b> and choose the Model
folder.</p>

<h3>The dish scale</h3>
<p>The app starts with a scale for each part of the dish, measured on 1400 x 933 pixel images: <b>Base 500 px = 86 mm</b> and
<b>Lid 522 px = 90 mm</b>, so it measures in mm straight away. Tools &gt; Dish Scale opens the calibration window: choose the
Base or the Lid (that part's scale is selected) and, only if you need to, press <b>Calibrate dish</b> and drag from the centre of the
dish to its inner rim; that replaces the scale of the selected part only. Both parts are saved together in one file,
<i>fungus_calibration.json</i>, in the Save folder and remembered by this program. The scale applies to every image of the same
size; if an image has another size, only the pixel count is saved and the mm columns stay empty until you calibrate again.</p>
"""


HOW_TO = """
<h2>How to measure fungus area</h2>

<h3>The dish scale</h3>
<p>The app already knows the scale of 1400 x 933 pixel images: <b>Base 500 px = 86 mm</b> and <b>Lid 522 px = 90 mm</b>. Choose
Base or Lid in <b>Tools &gt; Dish Scale</b> to use that part's scale. Calibrate only if your images have another size or the circle
from <b>Check dish size</b> does not fit your dish; this replaces the scale of the selected part only, and both parts are
kept in one file.</p>
<ol>
<li>Click an image of a dish, then open <b>Tools &gt; Dish Scale</b>.</li>
<li>Choose the <b>Base</b> (86 mm inside) or the <b>Lid</b> (90 mm inside), check the inner diameter, and press
<b>Calibrate dish</b>.</li>
<li>Drag from the centre of the dish to its inner rim. Fine-tune the circle: drag its edge, hold <b>D</b> and move the mouse
(let go to set it), hold <b>+</b> or <b>-</b>, <b>Shift + drag</b> moves it, right-click the circle to type the size.
<b>Check dish size</b> shows the saved circle again on another picture so you can compare it.</li>
<li>Press <b>Accept</b> (or Enter). The scale is shown in mm per pixel.</li>
</ol>

<h3>For the pictures</h3>
<ol>
<li><b>Model</b>: the models in the <b>trained_model</b> folder of the project folder are found when the app opens. Otherwise press
<i>Browse&hellip;</i> and choose the Model folder (one subfolder per model, each with its .pt file). Choose the model in the
drop-down; if there is only one it is chosen for you.</li>
<li>Choose the <b>Image folder</b> (the pictures; subfolders are included, and a picture that exists in several formats is
listed once) and the <b>Save folder</b> (File menu: Ctrl + O, Ctrl + Shift + O). These two folders are not chosen automatically.</li>
<li>Click a picture in the list. Mouse wheel = zoom, drag or middle button = move, F = fit to the window.</li>
<li>Press <b>Measure</b> (or Ctrl + M). The fungus is outlined on the picture and the four numbers appear on the image and in the line under it.</li>
<li>Click the next picture. Measured pictures are marked with a tick; click one to see its saved overlay and numbers.</li>
<li>To measure the whole Image folder at once press <b>Measure All</b> (File menu too). The images are measured one after
the other and a small progress bar under the button shows how far it is. The button reads <b>Stop</b> while it runs: the image being measured is finished, then it stops. The folders,
the model and the dish scale are locked until it is done. Every image gets its overlay and its CSV rows, exactly as with Measure (images
measured before are measured again and their rows replaced). An image that cannot be opened is skipped and named in the message at the end.</li>
</ol>

<h3>Good to know</h3>
<ul>
<li>Look at the outline before you trust a number. If the model outlines something that is not fungus (a reflection, haze), that
picture is a good one to add to the training data in Fungus Area Measure.</li>
<li>The overlay colour, fill and outline are in <b>Tools &gt; Overlay Settings</b>. They only change how the picture looks,
not the measured area.</li>
<li>If fungus_area.csv is open in Excel it cannot be written: close it and press Measure again.</li>
<li>Calibrate again whenever the picture size or the camera set-up changes.</li>
<li>The program writes a log of every run into the <b>logs</b> folder next to it (<b>Help &gt; Open the log folder</b>): what it did
and, if it crashes, quits by itself or hangs, what went wrong. Send the newest log file when you report a problem.</li>
</ul>
"""


TOPICS = [("general", "General info", GENERAL),
              ("howto", "How to measure fungus area", HOW_TO)]
