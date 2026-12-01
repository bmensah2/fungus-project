"""The help texts of Fungus Area Measure."""
from __future__ import annotations


HINT_LINE = ("Drag from one corner to the opposite corner. "
             "SAM: Click = fungus, right-click = not fungus, Backspace = undo. "
             "Wheel = zoom, middle button or Ctrl + drag = pan, F = fit.")


GENERAL = """
<h2>Fungus Area Measure</h2>
<p>This program measures the area of a fungus colony on a Petri dish picture. For every picture you outline the colony;
the program then reports its size in pixels and, once the dish scale is set, in mm&sup2; and cm&sup2;.</p>

<h3>What is measured</h3>
<table cellspacing="0" cellpadding="3">
<tr><td><b>Area px</b></td><td>the number of pixels inside the colony outline.</td></tr>
<tr><td><b>Area mm&sup2; / cm&sup2;</b></td><td>the area in real units, from the dish scale (mm per pixel).</td></tr>
<tr><td><b>Dish %</b></td><td>the colony area as a percentage of the dish area.</td></tr>
<tr><td><b>&Oslash; mm</b></td><td>the diameter of a circle with the same area as the colony.</td></tr>
</table>
<p>Tools &gt; Formulas shows every calculation, filled in with the numbers of the picture on screen.</p>

<h3>Two ways to outline the colony</h3>
<p><b>SAM</b> (Segment Anything) is ticked when the program starts, if it is installed and its weights are downloaded.
You draw a box around the colony and SAM finds its edge. Click on the fungus (left) or on the background (right) only
when the outline needs fixing. <b>Threshold</b> finds the colony from how bright it is: everything brighter than the
L Threshold inside your selection counts as fungus (Tools &gt; Threshold Settings). Only one of the two is ticked at a
time. If SAM is not set up yet, press <i>Setup&hellip;</i> in the Outline method box.</p>

<h3>Folders and results</h3>
<p>Choose the <b>Parent folder</b> (the pictures; its subfolders are included, and a picture that exists in several
formats is listed once: PNG over TIF over JPG over RAW) and the <b>Save folder</b> (File menu). Nothing is chosen
automatically; the Browse dialogs open where you were last. When you press <b>Measure</b> the program saves, in the
Save folder:</p>
<ul>
<li><b>fungus_measurements.csv</b> - one row per picture (measuring a picture again replaces its row);</li>
<li><b>images/</b> - a picture of the result for each measured image, and <b>masks/</b> - its mask;</li>
<li><b>dataset/</b> - the picture, its mask and a manifest.csv, ready for the Fungus Training Studio.</li>
</ul>
<p>The dish scales of the Base and of the Lid are kept together in one small file, fungus_calibration.json (in the project
folder and the Save folder), so you do not have to calibrate again for pictures of the same size.</p>
<p>Double-click a picture in the list to rename it (the saved files are renamed too). Double-click a row of the table
on the right to go to that picture.</p>
"""


HOW_TO = """
<h2>How to measure fungus area</h2>

<h3>The dish scale</h3>
<p>The program starts with a scale for each part of the dish, measured on 1400 x 933 pixel pictures:
<b>Base 500 px = 86 mm</b> and <b>Lid 522 px = 90 mm</b>. Both are kept in one file, fungus_calibration.json. Choosing Base or Lid
in the Dish Scale window selects that part's scale. Calibrate only when your pictures have another size or camera set-up, or
<b>Check dish size</b> shows that the circle does not fit your dish. <b>Calibrate dish</b> replaces the scale of the selected
part only.</p>
<ol>
<li>Open <b>Tools &gt; Dish Scale</b>. Choose which part of the dish you will trace: <b>Base</b> (86 mm inside) or
<b>Lid</b> (90 mm inside) and check the inner diameter.</li>
<li>Select a picture, press <b>Calibrate dish</b>, then drag from the centre of the dish to its inner rim.</li>
<li>Fine-tune the circle: drag its edge, hold <b>D</b> and move the mouse (let go to set it), hold <b>+</b> or
<b>-</b>, or right-click the circle to type the size. <b>Shift + drag</b> moves the circle.
<b>Check dish size</b> shows the saved circle again so you can compare it with another picture.</li>
<li>Press <b>Accept</b> (or Enter). The scale is shown in mm per pixel. It applies to every picture of the same size.</li>
</ol>

<h3>For every picture</h3>
<ol>
<li>Choose the <b>Parent folder</b> and the <b>Save folder</b> (File menu), then click a picture in the list.</li>
<li>Choose the outline method in the <b>Outline method</b> box: <b>SAM</b> or <b>Threshold</b>.</li>
<li>Open <b>Tools &gt; Annotation tools</b> and pick a selection tool (Rectangle, Circle, Polygon or Freehand), or use
its key (R, C, P, B). Draw a selection around the colony. Keep the whole colony inside it: the program warns you when
the selection cuts the colony.</li>
<li><b>SAM:</b> the box is enough in most pictures. If the outline includes something that is not fungus, right-click it;
if it misses a part of the colony, left-click on that part. Backspace removes the last click. You do not need
extra clicks when the outline is already right.<br>
<b>Threshold:</b> if the outline is too big or too small, open <b>Tools &gt; Threshold Settings</b> and change the
L Threshold (lower it when the colony is missed). Turn on <b>Lightness</b> (L) to see what the threshold sees.</li>
<li>Look at the green overlay and the red outline. When it follows the colony, press <b>Measure</b> (or Ctrl + M).</li>
<li>The result appears above the picture and in the table on the right, and is saved. Click the next picture.</li>
</ol>

<h3>Good to know</h3>
<ul>
<li>Pictures that are measured are marked with a tick in the list; clicking one shows what was saved. Measure it again to
replace the result.</li>
<li>Every Measure also adds the picture and its mask to the <b>dataset</b> folder, which the Fungus Training Studio uses to
train a model. Outline carefully: the model learns from your masks.</li>
<li>If the picture size changes (another camera setting), calibrate the dish again; the program tells you when the saved
scale does not fit the picture.</li>
</ul>
"""


KEYS = """
<h2>Mouse and keyboard</h2>
<p><b>In short:</b></p>
<p>""" + HINT_LINE + """</p>

<h3>Selection tools (Tools &gt; Annotation tools)</h3>
<table cellspacing="0" cellpadding="3">
<tr><td width="90"><b>R</b></td><td>Rectangle - drag from one corner to the opposite corner.</td></tr>
<tr><td><b>C</b></td><td>Circle - drag from the centre of the colony outwards.</td></tr>
<tr><td><b>P</b></td><td>Polygon - click each corner; double-click or Enter closes it, Backspace removes the last point.</td></tr>
<tr><td><b>B</b></td><td>Freehand - hold the mouse button and draw around the colony, then let go.</td></tr>
<tr><td><b>H</b></td><td>Pan - drag to move the picture.</td></tr>
<tr><td><b>X</b></td><td>Clear the selection.</td></tr>
<tr><td><b>F</b></td><td>Fit - show the whole picture.</td></tr>
<tr><td><b>L</b></td><td>Lightness - show what the threshold sees (press again to go back).</td></tr>
</table>

<h3>Picture</h3>
<table cellspacing="0" cellpadding="3">
<tr><td width="190"><b>Mouse wheel</b></td><td>zoom in and out.</td></tr>
<tr><td><b>Middle button drag, or Ctrl + drag</b></td><td>move (pan) the picture.</td></tr>
<tr><td><b>Esc</b></td><td>cancel what you are drawing, or the calibration.</td></tr>
<tr><td><b>Enter</b></td><td>close a polygon, or accept the dish calibration.</td></tr>
</table>

<h3>SAM</h3>
<table cellspacing="0" cellpadding="3">
<tr><td width="190"><b>Left click</b></td><td>this is fungus.</td></tr>
<tr><td><b>Right click</b></td><td>this is not fungus.</td></tr>
<tr><td><b>Backspace</b></td><td>undo the last click.</td></tr>
</table>

<h3>Dish circle (calibration and Check dish size)</h3>
<table cellspacing="0" cellpadding="3">
<tr><td width="190"><b>Drag the edge</b></td><td>change the size.</td></tr>
<tr><td><b>Hold D + move the mouse</b></td><td>the circle follows the mouse; let go to set the size.</td></tr>
<tr><td><b>+ / - (or arrow keys)</b></td><td>grow or shrink it (hold for bigger steps, Shift for 5&times;).</td></tr>
<tr><td><b>Shift + drag</b></td><td>move the circle.</td></tr>
<tr><td><b>Right-click the circle</b></td><td>type the size.</td></tr>
</table>

<h3>Program</h3>
<table cellspacing="0" cellpadding="3">
<tr><td width="190"><b>Ctrl + M</b></td><td>Measure.</td></tr>
<tr><td><b>Ctrl + O</b></td><td>choose the Parent folder.</td></tr>
<tr><td><b>Ctrl + Shift + O</b></td><td>choose the Save folder.</td></tr>
<tr><td><b>Ctrl + Q</b></td><td>quit.</td></tr>
<tr><td><b>F1</b></td><td>this help.</td></tr>
<tr><td><b>Double-click a picture in the list</b></td><td>rename it.</td></tr>
<tr><td><b>Double-click a row in the table</b></td><td>go to that picture.</td></tr>
</table>
<p>The letter keys do not work while you are typing in a text box.</p>
"""


TOPICS = [("general", "General info", GENERAL),
          ("howto", "How to measure fungus area", HOW_TO),
          ("keys", "Mouse and keyboard", KEYS)]
