#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <OgreQuaternion.h>
#include <OgreSceneManager.h>
#include <OgreSceneNode.h>
#include <OgreVector3.h>
#include <OgreColourValue.h>

#include <people_msgs/msg/people_tracks.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/frame_manager_iface.hpp>
#include <rviz_common/properties/color_property.hpp>
#include <rviz_common/properties/float_property.hpp>
#include <rviz_common/ros_topic_display.hpp>
#include <rviz_rendering/objects/arrow.hpp>
#include <rviz_rendering/objects/billboard_line.hpp>
#include <rviz_rendering/objects/movable_text.hpp>
#include <rviz_rendering/objects/shape.hpp>
#include <std_msgs/msg/header.hpp>

namespace people_rviz_plugins_pkg
{

class PeopleTrackDisplay
  : public rviz_common::RosTopicDisplay<people_msgs::msg::PeopleTracks>
{
  Q_OBJECT

public:
  PeopleTrackDisplay()
  {
    color_property_ = new rviz_common::properties::ColorProperty(
      "Color", QColor(60, 180, 255),
      "Color of the person cylinder and velocity arrow.",
      this, SLOT(updateColorAndAlpha()));

    alpha_property_ = new rviz_common::properties::FloatProperty(
      "Alpha", 0.85,
      "Opacity of the person cylinder and velocity arrow.",
      this, SLOT(updateColorAndAlpha()));
    alpha_property_->setMin(0.0);
    alpha_property_->setMax(1.0);

    cylinder_radius_property_ = new rviz_common::properties::FloatProperty(
      "Cylinder Radius", 0.25,
      "Radius of the displayed person cylinder in metres.",
      this, SLOT(updateGeometry()));
    cylinder_radius_property_->setMin(0.01);

    cylinder_height_property_ = new rviz_common::properties::FloatProperty(
      "Cylinder Height", 1.70,
      "Height of the displayed person cylinder in metres.",
      this, SLOT(updateGeometry()));
    cylinder_height_property_->setMin(0.01);

    arrow_length_property_ = new rviz_common::properties::FloatProperty(
      "Arrow Length", 0.80,
      "Fixed length of the velocity direction arrow in metres.",
      this, SLOT(updateGeometry()));
    arrow_length_property_->setMin(0.01);

    covariance_scale_property_ = new rviz_common::properties::FloatProperty(
      "Covariance Scale", 2.0,
      "Number of standard deviations used for the x/y covariance ellipse.",
      this, SLOT(updateGeometry()));
    covariance_scale_property_->setMin(0.0);

    covariance_alpha_property_ = new rviz_common::properties::FloatProperty(
      "Covariance Alpha", 0.25,
      "Opacity of the x/y covariance ellipse.",
      this, SLOT(updateColorAndAlpha()));
    covariance_alpha_property_->setMin(0.0);
    covariance_alpha_property_->setMax(1.0);
  }

  ~PeopleTrackDisplay() override = default;

protected:
  void onInitialize() override
  {
    RTDClass::onInitialize();

    updateColorAndAlpha();
    updateGeometry();
  }

  void reset() override
  {
    RTDClass::reset();
    for (auto & visual : visuals_) {
      visual.setVisible(false);
    }
  }

private Q_SLOTS:
  void updateColorAndAlpha()
  {
    const QColor color = color_property_->getColor();
    const float alpha = alpha_property_->getFloat();
    const float red = static_cast<float>(color.redF());
    const float green = static_cast<float>(color.greenF());
    const float blue = static_cast<float>(color.blueF());

    for (auto & visual : visuals_) {
      visual.cylinder->setColor(red, green, blue, alpha);
      visual.head->setColor(red, green, blue, alpha);
      visual.arrow->setColor(red, green, blue, alpha);
      visual.covariance->setColor(1.0F, 0.9F, 0.05F, covariance_alpha_property_->getFloat());
    }
  }

  void updateGeometry()
  {
    applyLastMessage();
  }

private:
  struct PersonVisual
  {
    PersonVisual(Ogre::SceneManager * scene_manager, Ogre::SceneNode * parent_node)
    : cylinder(std::make_unique<rviz_rendering::Shape>(
        rviz_rendering::Shape::Cylinder, scene_manager, parent_node)),
      head(std::make_unique<rviz_rendering::Shape>(
        rviz_rendering::Shape::Sphere, scene_manager, parent_node)),
      covariance(std::make_unique<rviz_rendering::BillboardLine>(scene_manager, parent_node)),
      arrow(std::make_unique<rviz_rendering::Arrow>(scene_manager, parent_node)),
      id_node(parent_node->createChildSceneNode()),
      id_text(std::make_unique<rviz_rendering::MovableText>(
        "0", "Liberation Sans", 0.45F, Ogre::ColourValue(1.0F, 1.0F, 0.0F, 1.0F)))
    {
      covariance->setLineWidth(0.035F);
      covariance->setMaxPointsPerLine(80);
      covariance->setNumLines(1);
      id_node->setInheritScale(false);
      id_node->setInheritOrientation(false);
      id_text->setTextAlignment(
        rviz_rendering::MovableText::H_CENTER,
        rviz_rendering::MovableText::V_BELOW);
      id_text->showOnTop(true);
      id_node->attachObject(id_text.get());
    }

    ~PersonVisual()
    {
      if (!id_node) {
        return;
      }
      id_node->detachAllObjects();
      id_node->getParentSceneNode()->removeAndDestroyChild(id_node);
    }

    PersonVisual(const PersonVisual &) = delete;
    PersonVisual & operator=(const PersonVisual &) = delete;
    PersonVisual(PersonVisual && other) noexcept
    : cylinder(std::move(other.cylinder)),
      head(std::move(other.head)),
      covariance(std::move(other.covariance)),
      arrow(std::move(other.arrow)),
      id_node(other.id_node),
      id_text(std::move(other.id_text))
    {
      other.id_node = nullptr;
    }
    PersonVisual & operator=(PersonVisual &&) = delete;

    void setVisible(bool visible)
    {
      cylinder->getRootNode()->setVisible(visible);
      head->getRootNode()->setVisible(visible);
      covariance->getSceneNode()->setVisible(visible);
      arrow->getSceneNode()->setVisible(visible);
      id_node->setVisible(visible);
    }

    std::unique_ptr<rviz_rendering::Shape> cylinder;
    std::unique_ptr<rviz_rendering::Shape> head;
    std::unique_ptr<rviz_rendering::BillboardLine> covariance;
    std::unique_ptr<rviz_rendering::Arrow> arrow;
    Ogre::SceneNode * id_node;
    std::unique_ptr<rviz_rendering::MovableText> id_text;
  };

  void processMessage(people_msgs::msg::PeopleTracks::ConstSharedPtr msg) override
  {
    last_msg_ = msg;
    applyLastMessage();
  }

  void applyLastMessage()
  {
    if (!last_msg_) {
      return;
    }

    ensureVisualCount(last_msg_->tracks.size());
    for (std::size_t i = 0; i < last_msg_->tracks.size(); ++i) {
      updatePersonVisual(visuals_[i], last_msg_->header, last_msg_->tracks[i]);
    }
    for (std::size_t i = last_msg_->tracks.size(); i < visuals_.size(); ++i) {
      visuals_[i].setVisible(false);
    }

    updateColorAndAlpha();
  }

  void ensureVisualCount(std::size_t count)
  {
    while (visuals_.size() < count) {
      visuals_.emplace_back(scene_manager_, scene_node_);
    }
  }

  void updatePersonVisual(
    PersonVisual & visual,
    const std_msgs::msg::Header & header,
    const people_msgs::msg::PersonTrack & track)
  {
    const auto & pose = track.pose.pose;
    Ogre::Vector3 base_position;
    Ogre::Quaternion orientation;
    if (!context_->getFrameManager()->transform(header, pose, base_position, orientation)) {
      visual.setVisible(false);
      return;
    }

    const float radius = cylinder_radius_property_->getFloat();
    const float height = cylinder_height_property_->getFloat();
    const float arrow_length = arrow_length_property_->getFloat();

    visual.cylinder->setPosition(base_position + Ogre::Vector3(0.0F, 0.0F, height * 0.5F));
    visual.cylinder->setOrientation(orientation);
    visual.cylinder->setScale(Ogre::Vector3(radius * 2.0F, radius * 2.0F, height));
    visual.cylinder->getRootNode()->setVisible(true);

    const float head_radius = radius * 0.85F;
    visual.head->setPosition(base_position + Ogre::Vector3(0.0F, 0.0F, height + head_radius));
    visual.head->setOrientation(orientation);
    visual.head->setScale(Ogre::Vector3(head_radius * 2.0F, head_radius * 2.0F, head_radius * 2.0F));
    visual.head->getRootNode()->setVisible(true);

    visual.id_text->setCaption(std::to_string(track.id));
    visual.id_text->setCharacterHeight(0.45F);
    visual.id_text->setColor(Ogre::ColourValue(1.0F, 1.0F, 0.0F, 1.0F));
    visual.id_text->showOnTop(true);
    visual.id_node->setPosition(
      base_position + Ogre::Vector3(0.0F, 0.0F, height + head_radius * 2.8F));
    visual.id_node->setVisible(true);

    updateCovarianceEllipse(visual, track.pose.covariance, base_position, orientation);

    Ogre::Vector3 direction(
      static_cast<Ogre::Real>(track.vel.pose.position.x),
      static_cast<Ogre::Real>(track.vel.pose.position.y),
      static_cast<Ogre::Real>(track.vel.pose.position.z));
    if (direction.squaredLength() < 1.0e-6F) {
      direction = orientation * Ogre::Vector3::UNIT_X;
    } else {
      direction = orientation * direction;
      direction.normalise();
    }

    const float head_length = std::min(0.20F, arrow_length * 0.30F);
    const float shaft_length = std::max(0.01F, arrow_length - head_length);
    visual.arrow->set(shaft_length, 0.045F, head_length, 0.13F);
    visual.arrow->setPosition(base_position + Ogre::Vector3(0.0F, 0.0F, height * 0.65F));
    visual.arrow->setDirection(direction);
    visual.arrow->getSceneNode()->setVisible(true);
  }

  void updateCovarianceEllipse(
    PersonVisual & visual,
    const std::array<double, 36> & covariance,
    const Ogre::Vector3 & base_position,
    const Ogre::Quaternion & orientation)
  {
    const float xx = static_cast<float>(std::max(0.0, covariance[0]));
    const float xy = static_cast<float>(0.5 * (covariance[1] + covariance[6]));
    const float yy = static_cast<float>(std::max(0.0, covariance[7]));

    const float trace = xx + yy;
    const float diff = xx - yy;
    const float root = std::sqrt(std::max(0.0F, diff * diff + 4.0F * xy * xy));
    const float lambda_major = std::max(0.0F, 0.5F * (trace + root));
    const float lambda_minor = std::max(0.0F, 0.5F * (trace - root));

    const float covariance_scale = covariance_scale_property_->getFloat();
    if (covariance_scale <= 0.0F || lambda_major <= 1.0e-9F) {
      visual.covariance->getSceneNode()->setVisible(false);
      return;
    }

    const Ogre::Vector3 rotated_x_axis = orientation * Ogre::Vector3::UNIT_X;
    const float frame_yaw = std::atan2(rotated_x_axis.y, rotated_x_axis.x);
    const float angle = frame_yaw + 0.5F * std::atan2(2.0F * xy, diff);
    const float major_radius = covariance_scale * std::sqrt(lambda_major);
    const float minor_radius = covariance_scale * std::sqrt(lambda_minor);
    const float ca = std::cos(angle);
    const float sa = std::sin(angle);
    const Ogre::Vector3 center = base_position + Ogre::Vector3(0.0F, 0.0F, 0.03F);
    constexpr float kPi = 3.14159265358979323846F;

    visual.covariance->clear();
    for (int i = 0; i <= 72; ++i) {
      const float theta = static_cast<float>(i) * 2.0F * kPi / 72.0F;
      const float local_x = major_radius * std::cos(theta);
      const float local_y = minor_radius * std::sin(theta);
      const float world_x = ca * local_x - sa * local_y;
      const float world_y = sa * local_x + ca * local_y;
      visual.covariance->addPoint(center + Ogre::Vector3(world_x, world_y, 0.0F));
    }
    visual.covariance->finishLine();
    visual.covariance->getSceneNode()->setVisible(true);
  }

  people_msgs::msg::PeopleTracks::ConstSharedPtr last_msg_;
  std::vector<PersonVisual> visuals_;
  rviz_common::properties::ColorProperty * color_property_;
  rviz_common::properties::FloatProperty * alpha_property_;
  rviz_common::properties::FloatProperty * cylinder_radius_property_;
  rviz_common::properties::FloatProperty * cylinder_height_property_;
  rviz_common::properties::FloatProperty * arrow_length_property_;
  rviz_common::properties::FloatProperty * covariance_scale_property_;
  rviz_common::properties::FloatProperty * covariance_alpha_property_;
};

}  // namespace people_rviz_plugins_pkg

PLUGINLIB_EXPORT_CLASS(people_rviz_plugins_pkg::PeopleTrackDisplay, rviz_common::Display)

#include "people_track_display.moc"
